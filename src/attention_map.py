import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

# --- Config ---
MERGE_SIZE = 2
MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "qwen3_8b")

# --- Model Download & Load ---
def download_model():
    print(f"Downloading model {MODEL_NAME}...")
    snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=MODEL_DIR,
        local_dir_use_symlinks=False,
    )
    print(f"✅ Model saved to {MODEL_DIR}")

def get_model():
    config_path = os.path.join(MODEL_DIR, "config.json")
    if not os.path.exists(MODEL_DIR) or not os.path.exists(config_path):
        download_model()

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation="eager",
    )
    return model, processor

# --- Attention Hooking ---
# Instead of storing full [heads, seq, seq], store only [n_vision] vector per layer
attention_store = {}   # idx -> 1D tensor of shape [n_vision]
original_forwards = {}

# These are set before each forward pass so hooks can slice correctly
_hook_start_idx = 0
_hook_end_idx   = 0
_hook_text_indices = []

def patch_attention_layers(model, layer_start, layer_end):
    attention_store.clear()

    try:
        llm_layers = model.model.language_model.layers
    except AttributeError:
        raise RuntimeError(
            "Cannot find layers at model.model.language_model.layers."
        )

    total      = len(llm_layers)
    layer_end  = min(int(layer_end), int(total))
    layer_start = int(layer_start)
    print(f"[INFO] Total LLM layers: {total}, patching [{layer_start}, {layer_end})")

    for idx in range(layer_start, layer_end):
        attn_module = llm_layers[idx].self_attn

        if idx not in original_forwards:
            original_forwards[idx] = attn_module.forward

        def make_patched_forward(orig_fwd, i):
            def patched_forward(*args, **kwargs):
                kwargs["output_attentions"] = True
                result = orig_fwd(*args, **kwargs)
                if isinstance(result, tuple) and len(result) >= 2 and result[1] is not None:
                    attn = result[1]  # [1, heads, seq, seq] on GPU

                    # Slice and aggregate ON GPU before moving to CPU
                    # text -> vision slice only: [heads, n_text, n_vision]
                    s = _hook_start_idx
                    e = _hook_end_idx
                    ti = _hook_text_indices

                    if len(ti) > 0 and e > s:
                        # [1, heads, seq, seq] -> mean over heads -> [seq, seq]
                        # then slice text rows and vision cols -> [n_text, n_vision]
                        # then mean over text -> [n_vision]
                        t2v = attn[0, :, ti, :][:, :, s:e]  # [heads, n_text, n_vision]
                        spatial = t2v.mean(dim=0).mean(dim=0)  # [n_vision]
                        attention_store[i] = spatial.detach().cpu().float()

                    del attn
                return result
            return patched_forward

        attn_module.forward = make_patched_forward(original_forwards[idx], idx)


def get_spatial_map(strategy="mean"):
    """Aggregate already-reduced [n_vision] vectors from attention_store."""
    layers = [attention_store[i] for i in sorted(attention_store.keys())]
    stacked = torch.stack(layers)  # [n_layers, n_vision]

    # Suppress sink tokens
    token_importance = stacked.mean(dim=0)  # [n_vision]
    threshold = token_importance.mean() + 3 * token_importance.std()
    sink_mask = token_importance > threshold
    print(f"  [sink] masking {sink_mask.sum().item()} / {sink_mask.shape[0]} visual tokens")
    stacked = stacked.clone()
    stacked[:, sink_mask] = 0.0

    if strategy in ("mean", "grad_free_sal"):
        spatial = stacked.mean(dim=0)
        if strategy == "grad_free_sal":
            threshold = spatial.mean()
            spatial = torch.clamp(spatial - threshold, min=0)

    elif strategy == "max_head":
        # With pre-aggregated data, just take the layer with highest variance
        layer_var = stacked.var(dim=1)
        best_layer = layer_var.argmax().item()
        spatial = stacked[best_layer]
        print(f"  [max_head] best layer: {best_layer}")

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return spatial


def generate_heatmap(model, processor, image_path, question,
                     layer_start=8, layer_end=12, strategy="mean"):
    global _hook_start_idx, _hook_end_idx, _hook_text_indices

    attention_store.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text",  "text": question},
            ],
        }
    ]

    # Extract the text message
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Extract the images and load media to GPU
    image_inputs, video_inputs = process_vision_info(messages)
    
    # Convert the extracted images and text into input tokens, Processor is a wrapper of vision encoder and a tokenizer
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )

    # Store the indices of image and text on cpu
    input_ids_cpu = inputs["input_ids"][0].clone()
    grid_thw_cpu  = inputs["image_grid_thw"][0].clone()

    seq_len   = len(input_ids_cpu)
    grid_h    = grid_thw_cpu[1].item()
    grid_w    = grid_thw_cpu[2].item()
    # Grouping patches together to reduce the number of visual tokens
    num_visual_tokens = int((grid_h * grid_w) // (MERGE_SIZE ** 2))

    vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vs_pos    = (input_ids_cpu == vision_start_id).nonzero(as_tuple=True)[0]
    start_idx = vs_pos[0].item() + 1
    end_idx   = start_idx + num_visual_tokens

    if end_idx > seq_len:
        print(f"[WARN] end_idx={end_idx} > seq_len={seq_len}, retrying without MERGE_SIZE")
        num_visual_tokens = int(grid_h * grid_w)
        end_idx = start_idx + num_visual_tokens

    text_indices = list(range(end_idx + 1, seq_len - 1))
    print(f"  [INFO] grid=({grid_h},{grid_w}), visual_tokens={num_visual_tokens}, "
          f"range=[{start_idx},{end_idx}), text_tokens={len(text_indices)}")

    # Set globals so hooks can slice correctly
    _hook_start_idx    = start_idx
    _hook_end_idx      = end_idx
    _hook_text_indices = text_indices

    # Patch layers after we know the indices
    patch_attention_layers(model, layer_start, layer_end)

    # GPU forward
    gpu_inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        model(**gpu_inputs)

    # Free GPU memory immediately
    del gpu_inputs, image_inputs, video_inputs, inputs, input_ids_cpu, grid_thw_cpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert len(attention_store) > 0, "No attention captured — check hooks"

    spatial_map = get_spatial_map(strategy)

    attention_store.clear()

    # Sharpen
    spatial_map = torch.clamp(spatial_map - spatial_map.quantile(0.5), min=0)

    def get_best_shape(n, ratio):
        bh, bw, bd = 1, n, float("inf")
        for h in range(1, int(np.sqrt(n)) + 1):
            if n % h == 0:
                w = n // h
                d = abs(w / h - ratio)
                if d < bd:
                    bd, bh, bw = d, h, w
        return bh, bw

    n    = spatial_map.shape[0]
    h, w = get_best_shape(n, grid_w / grid_h)
    try:
        heatmap = spatial_map.reshape(h, w).numpy()
    except RuntimeError:
        side    = int(np.sqrt(n))
        heatmap = spatial_map[:side * side].reshape(side, side).numpy()

    p_low  = np.percentile(heatmap, 70)
    p_high = np.percentile(heatmap, 99)
    heatmap = np.clip((heatmap - p_low) / (p_high - p_low + 1e-8), 0, 1)

    print(f"  [heatmap] std={heatmap.std():.4f}, hot_pixels={np.count_nonzero(heatmap > 0.3)}")
    return heatmap, image


def main():
    base_dir = "data"
    json_path = os.path.join(base_dir, "problems.json")
    output_dir = os.path.join(base_dir, "heatmaps_aux")
    os.makedirs(output_dir, exist_ok=True)

    configs = [
        (8, 12, "mean", "Early Mean (8–12)"),
        (12, 16, "mean", "Transition Mean (12–16)"),
        (16, 20, "mean", "Mid Mean (16–20)"),
        (20, 24, "mean", "Deep Mid Mean (20–24)"),
        (20, 24, "max_head", "Deep Mid Max Head (20–24)"),
        (20, 24, "grad_free_sal", "Deep Mid GradFree (20–24)"),
        (24, 28, "mean", "Late Mid Mean (24–28)"),
        (28, 32, "mean", "Late Mean (28–32)"),
        (32, 36, "mean", "Final Layers Mean (32–36)")
    ]

    print(f"[INFO] Loading model {MODEL_NAME} on {DEVICE}...")
    model, processor = get_model()
    model.eval()

    print(f"[INFO] Loading data from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        problems = json.load(f)

    for i, problem in enumerate(problems):
        problem_id     = problem.get("id", f"unknown_id_{i}")
        q_text         = problem.get("question")
        q_img_rel_path = problem.get("assistant_image")

        if not q_img_rel_path or not q_text:
            print(f"[SKIP] Problem {problem_id} missing question or image.")
            continue

        q_img_full_path = os.path.join(base_dir, q_img_rel_path)
        if not os.path.exists(q_img_full_path):
            print(f"[SKIP] Image not found: {q_img_full_path}")
            continue

        print(f"\n[{i+1}/{len(problems)}] Processing: {problem_id}")

        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        axes = axes.flatten()

        for ax, (ls, le, strat, label) in zip(axes, configs):
            print(f"  → {label}")
            heatmap, image = generate_heatmap(
                model, processor, q_img_full_path, q_text, ls, le, strat
            )
            ax.imshow(image)
            extent = [0, image.width, image.height, 0]
            ax.imshow(heatmap, cmap="jet", alpha=0.55, extent=extent, interpolation="bilinear")
            ax.set_title(label, fontsize=10)
            ax.axis("off")

        plt.suptitle(f"Attention Heatmap: {problem_id}", fontsize=14, y=1.01)
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"{problem_id}.png")
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"[SUCCESS] Saved → {save_path}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()