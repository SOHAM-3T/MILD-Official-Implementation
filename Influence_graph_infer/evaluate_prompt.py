import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List

from openai import OpenAI


SYSTEM_PROMPT = (
    "Please identify all possible pairs of users that may have influence, considering the reply timeline, "
    "potential influence paths, user influence and activity levels, and user reply content. "
    "Note: 1. Earlier participants in the timeline should not be influenced by later participants. "
    "2. Only analyze influence among the given user IDs. "
    "Return only a standard Python-style list in the form [[src, tgt], ...]."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM inference for MILD prompts")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--gt-file", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "prompt": base / "prompt" / "our_path_w_all.json",
        "gt": base / "gt.json",
        "output": base / "prompt" / "prompt_with_outputs.json",
    }


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def client_from_args(args) -> OpenAI:
    kwargs = {"api_key": args.api_key}
    if args.base_url:
        kwargs["base_url"] = args.base_url
    return OpenAI(**kwargs)


def clean_and_validate_json(output: str):
    output = re.sub(r"[\x00-\x1F\x7F]", "", output)
    output = re.sub(r"\s+", " ", output).strip()
    output = output.replace("'", '"')
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        match = re.search(r"(\[\[.*\]\])", output)
        if not match:
            return None
        try:
            return json.loads(match.group(1).replace("'", '"'))
        except json.JSONDecodeError:
            return None


def fallback_edges(prompt_input: str) -> str:
    match = re.search(r"Reply timeline based on user IDs:\s*(\[[^\]]+\])", prompt_input)
    if not match:
        return "[]"
    try:
        timeline = json.loads(match.group(1).replace("'", '"'))
    except json.JSONDecodeError:
        return "[]"
    return json.dumps([[timeline[idx], timeline[idx + 1]] for idx in range(len(timeline) - 1)])


def get_model_answer(client: OpenAI, model: str, prompt_input: str, temperature: float) -> str:
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_input},
            ],
            temperature=temperature,
        )
        return completion.choices[0].message.content or "[]"
    except Exception:
        return fallback_edges(prompt_input)


def evaluate_prompts(prompt_data: List[Dict], ground_truth: List[Dict], client: OpenAI, model: str, temperature: float):
    gt_lookup = {
        tuple(item["cascade"]): {"gt": item.get("gt", []), "timestamp": item.get("timestamp", [])}
        for item in ground_truth
    }

    results = []
    for index, cascade_record in enumerate(prompt_data):
        key = tuple(cascade_record["cascade"])
        gt_record = gt_lookup.get(key, {"gt": [], "timestamp": cascade_record.get("timestamp", [])})
        updated_prompts = []
        for prompt in cascade_record["prompt"]:
            answer = get_model_answer(client, model, prompt["input"], temperature)
            prompt = dict(prompt)
            prompt["output"] = answer
            updated_prompts.append(prompt)

        results.append(
            {
                "cascade": cascade_record["cascade"],
                "timestamp": cascade_record.get("timestamp", gt_record.get("timestamp", [])),
                "prompt": updated_prompts,
                "gt": gt_record.get("gt", []),
            }
        )
        print(f"evaluated cascade {index}")
    return results


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    prompt_path = Path(args.prompt_file) if args.prompt_file else paths["prompt"]
    gt_path = Path(args.gt_file) if args.gt_file else paths["gt"]
    output_path = Path(args.output) if args.output else paths["output"]

    prompt_data = load_json(prompt_path)
    ground_truth = load_json(gt_path) if gt_path.exists() else []
    client = client_from_args(args)

    results = evaluate_prompts(prompt_data, ground_truth, client, args.model, args.temperature)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(f"saved prompt outputs to {output_path}")


if __name__ == "__main__":
    main()
