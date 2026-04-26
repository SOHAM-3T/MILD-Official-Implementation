import argparse
import json
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

from utils.influence_features import (
    aggregate_feature_means,
    cascade_max_positive_delta,
    profile_affinity_score,
    sentiment_alignment_score,
    text_jaccard_similarity,
    temporal_gap_score,
)


WEIGHT_COEFFICIENTS = {
    "topology_prior": 0.35,
    "temporal_gap_score": 0.30,
    "sentiment_alignment_score": 0.20,
    "content_similarity_score": 0.10,
    "profile_affinity_score": 0.05,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build weighted cascade bias attention records from existing MILD outputs")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset")
    parser.add_argument("--cascade-file", default=None)
    parser.add_argument("--filtered-tweets-file", default=None)
    parser.add_argument("--profile-file", default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "cascade": base / "cascade_biasatt.json",
        "filtered_tweets": base / "filtered_tweets.json",
        "profile": base / "augmented_user_profile.json",
        "output": base / "cascade_biasatt_weighted.json",
    }


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_filtered_tweet_index(records: List[Dict]) -> Dict[Tuple[Tuple[int, ...], Tuple[str, ...]], Dict]:
    index = {}
    for record in records:
        cascade = [int(record["original user"])]
        timestamps = [str(record["post time"])]
        for entry in record.get("cascade", []):
            cascade.append(int(entry["user"]))
            timestamps.append(str(entry["time"]))
        index[(tuple(cascade), tuple(timestamps))] = record
    return index


def record_content_maps(filtered_record: Dict) -> Tuple[Dict[str, str], Dict[str, object]]:
    content_lookup = {str(filtered_record["original user"]): filtered_record.get("content", "")}
    timestamp_lookup = {str(filtered_record["original user"]): filtered_record.get("post time")}

    for cascade_entry in filtered_record.get("cascade", []):
        user_id = str(cascade_entry["user"])
        content_lookup.setdefault(user_id, cascade_entry.get("content", ""))
        timestamp_lookup.setdefault(user_id, cascade_entry.get("time"))
    return content_lookup, timestamp_lookup


def matching_filtered_record(filtered_index: Mapping[Tuple[Tuple[int, ...], Tuple[str, ...]], Dict], cascade_record: Dict) -> Dict:
    cascade_key = tuple(int(item) for item in cascade_record.get("cascade", []))
    timestamp_key = tuple(str(item) for item in cascade_record.get("timestamp", []))
    matched = filtered_index.get((cascade_key, timestamp_key))
    if matched:
        return matched

    for (full_cascade, full_timestamps), record in filtered_index.items():
        if full_cascade[: len(cascade_key)] == cascade_key and full_timestamps[: len(timestamp_key)] == timestamp_key:
            return record
    return {}


def compute_edge_weight(features: Mapping[str, float]) -> float:
    weight = sum(WEIGHT_COEFFICIENTS[key] * features.get(key, 0.0) for key in WEIGHT_COEFFICIENTS)
    return max(0.0, min(1.0, weight))


def build_weighted_edges(cascade_record: Dict, filtered_record: Dict, profile: Mapping[str, Dict]) -> Tuple[List[Dict], Dict[str, float]]:
    if not filtered_record:
        return [], {}

    content_lookup, timestamp_lookup = record_content_maps(filtered_record)
    max_positive_delta = cascade_max_positive_delta(timestamp_lookup)

    weighted_edges = []
    for src, tgt in cascade_record.get("bias_att", []):
        src_id = str(src)
        tgt_id = str(tgt)

        src_profile = profile.get(src_id, {})
        features = {
            "topology_prior": 1.0,
            "temporal_gap_score": temporal_gap_score(timestamp_lookup.get(src_id), timestamp_lookup.get(tgt_id), max_positive_delta)
            if src_id in timestamp_lookup and tgt_id in timestamp_lookup
            else 0.0,
            "sentiment_alignment_score": sentiment_alignment_score(content_lookup.get(src_id, ""), content_lookup.get(tgt_id, "")),
            "content_similarity_score": text_jaccard_similarity(content_lookup.get(src_id, ""), content_lookup.get(tgt_id, "")),
            "profile_affinity_score": profile_affinity_score(src_profile),
        }

        weighted_edges.append(
            {
                "src": src_id,
                "tgt": tgt_id,
                "weight": compute_edge_weight(features),
                "features": {key: round(float(value), 6) for key, value in features.items()},
            }
        )

    return weighted_edges, aggregate_feature_means(weighted_edges)


def build_weighted_records(cascade_records: List[Dict], filtered_records: List[Dict], profile: Mapping[str, Dict]) -> List[Dict]:
    filtered_index = build_filtered_tweet_index(filtered_records)
    weighted_records = []

    for index, cascade_record in enumerate(cascade_records):
        filtered_record = matching_filtered_record(filtered_index, cascade_record)
        weighted_edges, feature_means = build_weighted_edges(cascade_record, filtered_record, profile)

        weighted_records.append(
            {
                "cascade": cascade_record["cascade"],
                "timestamp": cascade_record.get("timestamp", []),
                "prompt": cascade_record.get("prompt", []),
                "bias_att": cascade_record.get("bias_att", []),
                "bias_att_weighted": weighted_edges,
                "bias_metadata": {
                    "edge_count": len(weighted_edges),
                    "feature_means": {key: round(float(value), 6) for key, value in feature_means.items()},
                },
                "gt": cascade_record.get("gt", []),
            }
        )
        print(f"built weighted bias_att for cascade {index}")

    return weighted_records


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    cascade_path = Path(args.cascade_file) if args.cascade_file else paths["cascade"]
    filtered_tweets_path = Path(args.filtered_tweets_file) if args.filtered_tweets_file else paths["filtered_tweets"]
    profile_path = Path(args.profile_file) if args.profile_file else paths["profile"]
    output_path = Path(args.output) if args.output else paths["output"]

    cascade_records = load_json(cascade_path)
    filtered_records = load_json(filtered_tweets_path)
    profile = load_json(profile_path)
    weighted_records = build_weighted_records(cascade_records, filtered_records, profile)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(weighted_records, handle, ensure_ascii=False, indent=2)
    print(f"saved weighted cascade bias attention to {output_path}")


if __name__ == "__main__":
    main()
