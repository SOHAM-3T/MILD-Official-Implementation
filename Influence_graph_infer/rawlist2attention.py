import argparse
import ast
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def parse_args():
    parser = argparse.ArgumentParser(description="Convert raw LLM prompt outputs into cascade_biasatt.json")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--input", default=None, help="Prompt output file override")
    parser.add_argument("--output", default=None, help="Final cascade_biasatt output path override")
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "input": base / "prompt" / "prompt_with_outputs.json",
        "output": base / "cascade_biasatt.json",
    }


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_output_string(raw: str) -> str:
    if raw is None:
        return ""
    cleaned = raw.strip()
    cleaned = cleaned.replace("null", "").replace("none", "").replace("error", "")
    if "true" in cleaned.lower() or "false" in cleaned.lower():
        return ""
    match = re.search(r"(\[\[.*\]\])", cleaned)
    return match.group(1) if match else ""


def parse_output_edges(raw: str) -> List[List[str]]:
    normalized = normalize_output_string(raw)
    if not normalized:
        return []
    try:
        parsed = ast.literal_eval(normalized)
    except (ValueError, SyntaxError):
        return []

    edges = []
    for edge in parsed:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            continue
        src, tgt = str(edge[0]), str(edge[1])
        if src.isdigit() and tgt.isdigit():
            edges.append([src, tgt])
    return edges


def dedupe_edges(edges: Iterable[Sequence[str]], cascade_ids: Sequence[int]) -> List[List[str]]:
    valid_ids = {str(item) for item in cascade_ids}
    merged = []
    seen = set()
    for src, tgt in edges:
        edge = (str(src), str(tgt))
        if edge[0] not in valid_ids or edge[1] not in valid_ids:
            continue
        if edge not in seen:
            seen.add(edge)
            merged.append([edge[0], edge[1]])
    return merged


def build_bias_attention_records(prompt_outputs: List[Dict]) -> List[Dict]:
    records = []
    for index, cascade_record in enumerate(prompt_outputs):
        raw_edges = []
        for prompt in cascade_record.get("prompt", []):
            raw_edges.extend(parse_output_edges(prompt.get("output", "")))

        records.append(
            {
                "cascade": cascade_record["cascade"],
                "timestamp": cascade_record.get("timestamp", []),
                "prompt": cascade_record.get("prompt", []),
                "bias_att": dedupe_edges(raw_edges, cascade_record["cascade"]),
                "gt": cascade_record.get("gt", []),
            }
        )
        print(f"built bias_att for cascade {index}")
    return records


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    input_path = Path(args.input) if args.input else paths["input"]
    output_path = Path(args.output) if args.output else paths["output"]

    prompt_outputs = load_json(input_path)
    records = build_bias_attention_records(prompt_outputs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    print(f"saved cascade bias attention to {output_path}")


if __name__ == "__main__":
    main()
