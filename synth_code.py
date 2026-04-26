import os
import json
import random
import re
from pathlib import Path
from google import genai
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GEMINI_API_KEY")


def load_templates(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
    if isinstance(data, list):
        out = {}
        for item in data:
            if not isinstance(item, dict):
                continue

            if "fallacy" in item and "template" in item:
                out[str(item["fallacy"])] = str(item["template"])
                continue

            for k, v in item.items():
                if isinstance(v, str):
                    out[str(k)] = v

        return out

    raise ValueError("templates.json must be an object or list of objects.")

def load_fallacies(filepath, fallacy_name):
    fallacies = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)

            has_target_fallacy = False
            for label in data.get("labels", []):
                if len(label) > 2 and label[2] == fallacy_name:
                    has_target_fallacy = True
                    break

            if has_target_fallacy:
                fallacies.append({
                    "text": data.get("text", ""),
                    "labels": data.get("labels", []),
                    "comments": data.get("comments", [])
                })

    return fallacies

def load_difference_goals(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            try:
                out[str(k)] = int(v)
            except (TypeError, ValueError):
                continue
        return out

    if isinstance(data, list):
        out = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            if "fallacy" in item and "difference_from_goal" in item:
                try:
                    out[str(item["fallacy"])] = int(item["difference_from_goal"])
                except (TypeError, ValueError):
                    pass
                continue
            for k, v in item.items():
                try:
                    out[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
        return out

    raise ValueError("difference.json must be an object or list of objects.")


def safe_filename(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9_\-\.]+", "_", name)


def main():
    base_dir = Path(__file__).resolve().parent
    project_root = base_dir.parent

    dataset_path = project_root / "data" / "gold_standard_dataset.jsonl"
    templates_path = project_root / "data" / "templates.json"
    differences_path = project_root / "data" / "difference.json"
    output_dir = project_root / "data" / "outputs"
    combined_output_path = output_dir / "all_responses.jsonl"
    default_difference_from_goal = 9

    output_dir.mkdir(parents=True, exist_ok=True)

    templates = load_templates(str(templates_path))
    difference_goals = load_difference_goals(str(differences_path))
    print(f"[INFO] Loaded {len(templates)} templates")
    print(f"[INFO] Loaded {len(difference_goals)} difference goals")

    if not templates:
        print("[STOP] templates.json is empty or invalid structure.")
        return

    client = genai.Client(api_key=key) if key else genai.Client()

    for fallacy_name, template in templates.items():
        difference_from_goal = difference_goals.get(fallacy_name, default_difference_from_goal)
        print(f"[RUN] {fallacy_name} (difference_from_goal={difference_from_goal})")
        examples = load_fallacies(str(dataset_path), fallacy_name)

        if not examples:
            print(f"[SKIP] No examples found for: {fallacy_name}")
            continue

        seed_example = random.choice(examples)

        prompt = (
            f"{template}\n\n"
            f"Fallacy name: {fallacy_name}\n"
            f"Use this real example as guidance (same output form/style). "
            f"Include location of fallacy in the label:\n"
            f"{json.dumps(seed_example, ensure_ascii=False)}\n\n"
            f"Return {difference_from_goal} new real-world examples.\n"
            f"DO NOT GIVE TOY EXAMPLES. DO NOT PREAMBLE. RETURN RESULTS IN JSONL FORMAT."
        )

        response = client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            contents=prompt
        )
        response_text = response.text or ""

        per_file = output_dir / f"{safe_filename(fallacy_name)}.json"
        with open(per_file, "w", encoding="utf-8") as f:
            f.write(response_text)

        record = {
            "fallacy_name": fallacy_name,
            "difference_from_goal": difference_from_goal,
            "template": template,
            "seed_example": seed_example,
            "response_text": response_text
        }
        with open(combined_output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[SAVED] {per_file}")

    print("[DONE]")

if __name__ == "__main__":
    main()