import json
import os
import io
from datasets import load_dataset
from PIL import Image

def load_image(img_data):
    """Converts raw dataset bytes into a PIL Image."""
    if img_data is None:
        return None
    if isinstance(img_data, bytes):
        return Image.open(io.BytesIO(img_data)).convert("RGB")
    elif isinstance(img_data, dict) and 'bytes' in img_data:
        return Image.open(io.BytesIO(img_data['bytes'])).convert("RGB")
    elif isinstance(img_data, list):
        return Image.open(io.BytesIO(bytes(img_data))).convert("RGB")
    else:
        try:
            return img_data.convert("RGB")
        except AttributeError:
            return None

def process_rows(data_subset, q_img_dir, a_img_dir):
    """Helper to process and save image files and return structured data."""
    processed_problems = []
    
    for i, row in enumerate(data_subset):
        problem_id = row.get("id", f"problem_{i}")
        
        # Process Question Image
        q_img_path = None
        q_img_raw = row.get("question_image")
        if q_img_raw:
            img = load_image(q_img_raw)
            if img:
                filename = f"{problem_id}_q.png"
                filepath = os.path.join(q_img_dir, filename)
                img.save(filepath, format="PNG")
                q_img_path = f"question_images/{filename}" 

        # Process Assistant Image
        a_img_path = None
        a_img_raw = row.get("assistant_image")
        if a_img_raw:
            img = load_image(a_img_raw)
            if img:
                filename = f"{problem_id}_a.png"
                filepath = os.path.join(a_img_dir, filename)
                img.save(filepath, format="PNG")
                a_img_path = f"assistant_images/{filename}" 

        processed_problems.append({
            "id": problem_id,
            "question": row.get("question"),
            "response": row.get("response"),
            "question_type": row.get("question_type"),
            "assistant_line": row.get("assistant_line"),
            "question_image": q_img_path,
            "assistant_image": a_img_path
        })
    return processed_problems

def main(top_n=None, specific_ids=None):
    base_dir = "data"
    q_img_dir = os.path.join(base_dir, "question_images")
    a_img_dir = os.path.join(base_dir, "assistant_images")
    os.makedirs(q_img_dir, exist_ok=True)
    os.makedirs(a_img_dir, exist_ok=True)

    print("Loading dataset 'OpenRaiser/Geoint'...")
    dataset = load_dataset("OpenRaiser/Geoint", split="train")

    # Mode 1: Fetch by Specific IDs
    if specific_ids:
        print(f"Fetching data for IDs: {specific_ids}")
        # Convert list to set for faster lookup
        id_set = set(str(i) for i in specific_ids)
        filtered_data = dataset.filter(lambda x: str(x["id"]) in id_set)
    
    # Mode 2: Fetch Top N (Filtered for images)
    else:
        print(f"Fetching Top {top_n} records with assistant images...")
        # Apply filter first to ensure we get valid samples
        dataset = dataset.filter(lambda x: x["assistant_image"] is not None)
        num_to_take = min(top_n or 10, len(dataset))
        filtered_data = dataset.select(range(num_to_take))

    problems = process_rows(filtered_data, q_img_dir, a_img_dir)

    # Save output
    json_output_path = os.path.join(base_dir, "problems.json")
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=4)
    print(f"Done! Saved {len(problems)} records to {json_output_path}")

if __name__ == "__main__":
    # --- CONFIGURATION ---
    # Option A: Use specific_ids (overrides top_n)
    main(specific_ids=["79dbd777-fbca-441f-9d04-303f7e9a10d6", "23828016-9366-4fe3-85b3-445b8f4e0cff"])
    
    # Option B: Use top_n
    # main(top_n=5)