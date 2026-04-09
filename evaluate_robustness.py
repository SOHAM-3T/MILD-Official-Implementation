import argparse
import json
from pathlib import Path
from typing import Dict, List

from utils.config import save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate robustness via real/fake path influence margins")
    parser.add_argument("--input", required=True, help="JSON file with real/fake path scores")
    parser.add_argument("--output", default=None, help="Optional output summary path")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14])
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def path_score(path_record: Dict) -> float:
    if "path_score" in path_record:
        return float(path_record["path_score"])
    edge_scores = [float(edge["influence_value"]) for edge in path_record.get("edges", [])]
    score = 1.0
    for value in edge_scores:
        score *= value
    return score


def summarize(records: List[Dict], thresholds: List[float]):
    margins = []
    for record in records:
        real_scores = [path_score(item) for item in record.get("real_paths", [])]
        fake_scores = [path_score(item) for item in record.get("fake_paths", [])]
        if not real_scores or not fake_scores:
            continue
        margin = (sum(real_scores) / len(real_scores)) - (sum(fake_scores) / len(fake_scores))
        margins.append(margin)

    summary = {
        "num_records": len(margins),
        "mean_margin": (sum(margins) / len(margins)) if margins else 0.0,
        "cdr": {},
    }
    for threshold in thresholds:
        if margins:
            summary["cdr"][str(threshold)] = sum(1 for margin in margins if margin > threshold) / len(margins)
        else:
            summary["cdr"][str(threshold)] = 0.0
    return summary


def main():
    args = parse_args()
    records = load_json(Path(args.input))
    summary = summarize(records, args.thresholds)
    if args.output:
        save_json(summary, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
