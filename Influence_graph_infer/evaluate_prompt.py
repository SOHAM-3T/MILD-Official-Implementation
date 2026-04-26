import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI


DEFAULT_SYSTEM_PROMPT = (
    "Please identify all possible pairs of users that may have influence, considering the reply timeline, "
    "potential influence paths, user influence and activity levels, and user reply content. "
    "Note: 1. Earlier participants in the timeline should not be influenced by later participants. "
    "2. Only analyze influence among the given user IDs. "
    "Return only a standard Python-style list in the form [[src, tgt], ...]."
)

DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"
DEFAULT_HOSTED_MODEL = "gpt-4o"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_LOCAL_API_KEY = "local-token"


def parse_args():
    parser = argparse.ArgumentParser(description="Run MILD prompt inference with hosted or local OpenAI-compatible backends")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--gt-file", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--backend", choices=["hosted", "local-vllm"], default="local-vllm")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-cascades", type=int, default=None)
    parser.add_argument("--start-cascade", type=int, default=0)
    parser.add_argument("--end-cascade", type=int, default=None)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "prompt": base / "prompt" / "our_path_w_all.json",
        "gt": base / "gt.json",
        "output": base / "prompt" / "prompt_with_outputs.json",
    }


def resolve_runtime_defaults(args):
    env_base_url = os.getenv("OPENAI_BASE_URL")
    env_api_key = os.getenv("OPENAI_API_KEY")

    if args.backend == "local-vllm":
        args.base_url = args.base_url or env_base_url or DEFAULT_LOCAL_BASE_URL
        args.api_key = args.api_key or env_api_key or DEFAULT_LOCAL_API_KEY
        args.model = args.model or DEFAULT_LOCAL_MODEL
    else:
        args.base_url = args.base_url or env_base_url
        args.api_key = args.api_key or env_api_key
        args.model = args.model or DEFAULT_HOSTED_MODEL


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, records: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)


def client_from_args(args) -> OpenAI:
    kwargs = {"api_key": args.api_key}
    if args.base_url:
        kwargs["base_url"] = args.base_url
    return OpenAI(**kwargs)


def fallback_edges(prompt_input: str) -> str:
    match = re.search(r"Reply timeline based on user IDs:\s*(\[[^\]]+\])", prompt_input)
    if not match:
        return "[]"
    try:
        timeline = json.loads(match.group(1).replace("'", '"'))
    except json.JSONDecodeError:
        return "[]"
    return json.dumps([[timeline[idx], timeline[idx + 1]] for idx in range(len(timeline) - 1)])


def get_model_answer(
    client: OpenAI,
    model: str,
    system_prompt: str,
    prompt_input: str,
    temperature: float,
    max_output_tokens: int,
    request_timeout: float,
    allow_fallback: bool,
) -> Tuple[str, Optional[str]]:
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_input},
            ],
            temperature=temperature,
            max_tokens=max_output_tokens,
            timeout=request_timeout,
        )
        return completion.choices[0].message.content or "[]", None
    except Exception as exc:  # pragma: no cover - network/model/runtime dependent
        if allow_fallback:
            return fallback_edges(prompt_input), str(exc)
        raise


def gt_lookup_from_records(ground_truth: List[Dict]) -> Dict[Tuple[int, ...], Dict]:
    return {
        tuple(item["cascade"]): {"gt": item.get("gt", []), "timestamp": item.get("timestamp", [])}
        for item in ground_truth
    }


def existing_record_lookup(output_path: Path) -> Dict[Tuple[int, ...], Dict]:
    if not output_path.exists():
        return {}
    return {tuple(record.get("cascade", [])): record for record in load_json(output_path)}


def prompt_is_complete(prompt: Dict) -> bool:
    return bool(str(prompt.get("output", "")).strip())


def record_is_complete(record: Dict) -> bool:
    prompts = record.get("prompt", [])
    return bool(prompts) and all(prompt_is_complete(prompt) for prompt in prompts)


def should_skip_record(existing_record: Optional[Dict]) -> bool:
    return existing_record is not None and record_is_complete(existing_record)


def output_record_from_existing_or_base(base_record: Dict, gt_record: Dict, existing_record: Optional[Dict]) -> Dict:
    if existing_record:
        return {
            "cascade": existing_record.get("cascade", base_record["cascade"]),
            "timestamp": existing_record.get("timestamp", base_record.get("timestamp", gt_record.get("timestamp", []))),
            "prompt": [dict(prompt) for prompt in existing_record.get("prompt", base_record.get("prompt", []))],
            "gt": existing_record.get("gt", gt_record.get("gt", [])),
        }

    return {
        "cascade": base_record["cascade"],
        "timestamp": base_record.get("timestamp", gt_record.get("timestamp", [])),
        "prompt": [dict(prompt) for prompt in base_record.get("prompt", [])],
        "gt": gt_record.get("gt", []),
    }


def snapshot_records(records_by_key: Dict[Tuple[int, ...], Dict], prompt_data: List[Dict]) -> List[Dict]:
    ordered = []
    for record in prompt_data:
        key = tuple(record["cascade"])
        if key in records_by_key:
            ordered.append(records_by_key[key])
    return ordered


def evaluate_prompts(
    prompt_data: List[Dict],
    ground_truth: List[Dict],
    client: OpenAI,
    args,
    output_path: Path,
):
    gt_lookup = gt_lookup_from_records(ground_truth)
    existing_lookup = existing_record_lookup(output_path) if args.resume and not args.overwrite else {}
    records_by_key: Dict[Tuple[int, ...], Dict] = dict(existing_lookup)

    evaluated_records: List[Dict] = []
    processed_since_save = 0
    selected_records = prompt_data[args.start_cascade : args.end_cascade]
    if args.max_cascades is not None:
        selected_records = selected_records[: args.max_cascades]

    for offset, cascade_record in enumerate(selected_records):
        source_index = args.start_cascade + offset
        key = tuple(cascade_record["cascade"])
        gt_record = gt_lookup.get(key, {"gt": [], "timestamp": cascade_record.get("timestamp", [])})
        existing_record = existing_lookup.get(key)

        if should_skip_record(existing_record):
            evaluated_records.append(existing_record)
            records_by_key[key] = existing_record
            print(f"skipped cascade {source_index} (already completed)")
            continue

        output_record = output_record_from_existing_or_base(cascade_record, gt_record, existing_record)
        updated_prompts = []

        for prompt_idx, prompt in enumerate(output_record["prompt"]):
            prompt = dict(prompt)
            if args.resume and prompt_is_complete(prompt):
                updated_prompts.append(prompt)
                continue

            try:
                answer, error_message = get_model_answer(
                    client=client,
                    model=args.model,
                    system_prompt=args.system_prompt,
                    prompt_input=prompt["input"],
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                    request_timeout=args.request_timeout,
                    allow_fallback=args.allow_fallback or args.backend == "hosted",
                )
                prompt["output"] = answer
                if error_message:
                    prompt["output_error"] = error_message
            except Exception as exc:
                if args.fail_fast:
                    raise
                prompt["output"] = ""
                prompt["output_error"] = str(exc)
            updated_prompts.append(prompt)

        output_record["prompt"] = updated_prompts
        evaluated_records.append(output_record)
        records_by_key[key] = output_record
        processed_since_save += 1
        print(f"evaluated cascade {source_index}")

        if args.save_every > 0 and processed_since_save >= args.save_every:
            save_json(output_path, snapshot_records(records_by_key, prompt_data) if args.resume and not args.overwrite else evaluated_records)
            print(f"saved partial prompt outputs to {output_path}")
            processed_since_save = 0

    return snapshot_records(records_by_key, prompt_data) if args.resume and not args.overwrite else evaluated_records


def main():
    args = parse_args()
    resolve_runtime_defaults(args)

    paths = dataset_paths(args.base_dir, args.dataset)
    prompt_path = Path(args.prompt_file) if args.prompt_file else paths["prompt"]
    gt_path = Path(args.gt_file) if args.gt_file else paths["gt"]
    output_path = Path(args.output) if args.output else paths["output"]

    if args.resume and args.overwrite:
        raise ValueError("Use either --resume or --overwrite, not both.")

    prompt_data = load_json(prompt_path)
    ground_truth = load_json(gt_path) if gt_path.exists() else []
    client = client_from_args(args)

    results = evaluate_prompts(prompt_data, ground_truth, client, args, output_path)
    save_json(output_path, results)
    print(f"saved prompt outputs to {output_path}")


if __name__ == "__main__":
    main()
