import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import networkx as nx
from utils.influence_features import seconds_between, sentiment_label

if not hasattr(nx, "from_numpy_matrix") and hasattr(nx, "from_numpy_array"):
    # textrank4zh still calls the removed NetworkX 2.x API.
    nx.from_numpy_matrix = nx.from_numpy_array

try:
    from textrank4zh import TextRank4Sentence
except ImportError:  # pragma: no cover - optional dependency
    TextRank4Sentence = None


def parse_args():
    parser = argparse.ArgumentParser(description="Construct MILD prompts from cascade data")
    parser.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    parser.add_argument("--base-dir", default="dataset", help="Dataset root directory")
    parser.add_argument("--max-cascade-len", type=int, default=200)
    parser.add_argument("--path-length-threshold", type=int, default=3)
    parser.add_argument("--dense-graph-cutoff", type=int, default=300)
    parser.add_argument(
        "--path-strategy",
        choices=["auto", "shortest", "simple"],
        default="auto",
        help="Path expansion strategy. 'shortest' is the safest option for large cascades.",
    )
    parser.add_argument("--enrich-prompts", action="store_true", help="Append temporal-gap and sentiment summaries to prompt text")
    parser.add_argument("--output", default=None, help="Output prompt file path override")
    return parser.parse_args()


def dataset_paths(base_dir: str, dataset: str) -> Dict[str, Path]:
    base = Path(base_dir) / dataset
    return {
        "graph": base / "graph.txt",
        "cooccurrence": base / "cooccurance_edges.txt",
        "filtered_tweets": base / "filtered_tweets.json",
        "profiles": base / "augmented_user_profile.json",
        "output": base / "prompt" / "our_path_w_all.json",
    }


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def create_graph(graph_path: Path, cooccurrence_path: Path) -> nx.DiGraph:
    graph = nx.DiGraph()
    with graph_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            src, tgt = line.split("\t")[:2]
            graph.add_edge(src, tgt)

    with cooccurrence_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2 or parts[0] == "user1":
                continue
            src, tgt = parts[:2]
            graph.add_edge(src, tgt)
            graph.add_edge(tgt, src)
    return graph


def bfs_single_source_paths(
    graph: nx.DiGraph,
    start_node: str,
    dense_graph_cutoff: int,
    length_threshold: int,
    path_strategy: str,
) -> List[List[str]]:
    if start_node not in graph:
        return []

    all_edge_nodes = set()
    paths = []
    shortest_paths = nx.single_source_shortest_path(graph, start_node)

    if len(shortest_paths) > 20:
        for target, path in shortest_paths.items():
            if len(path) >= length_threshold:
                all_edge_nodes.update(path)
                paths.append(path)
                use_simple_paths = path_strategy == "simple" or (
                    path_strategy == "auto" and len(graph.edges) < dense_graph_cutoff
                )
                if use_simple_paths:
                    candidate_paths = list(nx.all_simple_paths(graph, start_node, target))
                else:
                    candidate_paths = list(nx.all_shortest_paths(graph, start_node, target))
                for candidate in candidate_paths:
                    if candidate != path:
                        all_edge_nodes.update(candidate)
                        paths.append(candidate)
        for target, path in shortest_paths.items():
            if len(path) == 2 and path[1] not in all_edge_nodes:
                paths.append(path)
    else:
        for _, path in shortest_paths.items():
            if len(path) >= 2:
                paths.append(path)

    deduped = []
    seen = set()
    for path in paths:
        key = tuple(path)
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def split_path(cascade_path: List[str], max_length: int = 5) -> List[List[str]]:
    chunks = []
    for idx in range(0, len(cascade_path), max_length - 1):
        chunk = cascade_path[idx : idx + max_length]
        if len(chunk) > 1:
            chunks.append(chunk)
    return chunks


def profile_name_to_id(profile: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    mapping = {}
    for user_id, attributes in profile.items():
        name = attributes.get("# name")
        if name:
            mapping[name] = user_id
    return mapping


def replace_username_with_id(text: str, user_id_dict: Dict[str, str]) -> str:
    def repl(match):
        username = match.group(1)
        user_id = user_id_dict.get(username)
        return f"supports user '{user_id}'" if user_id else ""

    return re.sub(r"@([^:\s]+):", repl, text)


def textrank(text: str) -> str:
    if not text:
        return ""
    if TextRank4Sentence is None:
        return text.split("//")[0].strip()
    tr4s = TextRank4Sentence()
    tr4s.analyze(text=text, lower=True, source="all_filters")
    sentences = tr4s.get_key_sentences(num=1)
    return sentences[0].sentence if sentences else text


def extract_key_sentence(input_string: str, name_id_dict: Dict[str, str]) -> str:
    if not input_string:
        return ""
    input_string = input_string.replace("转发微博", "支持")
    text = textrank(input_string)
    return replace_username_with_id(text, name_id_dict)


def cascade_content(data: Dict, max_cascade_len: int):
    users = [int(data["original user"])]
    timestamps = [data["post time"]]
    user_content = {str(data["original user"]): data.get("content", "")}

    for index, cascade in enumerate(data.get("cascade", [])):
        if index >= max_cascade_len:
            break
        user = cascade["user"]
        users.append(int(user))
        timestamps.append(cascade["time"])
        user_content[str(user)] = cascade.get("content", "")
    return users, timestamps, user_content


def format_temporal_gap_summary(path: List[str], timestamp_lookup: Dict[str, str]) -> str:
    segments = []
    for src, tgt in zip(path, path[1:]):
        if src not in timestamp_lookup or tgt not in timestamp_lookup:
            continue
        delta_seconds = max(0.0, seconds_between(timestamp_lookup[src], timestamp_lookup[tgt]))
        minutes = round(delta_seconds / 60.0, 2)
        segments.append(f"{src}->{tgt}: {minutes} minutes")
    return "; ".join(segments)


def construct_prompt_records(users, name_id_dict, user_content, paths, profile, timestamp_lookup, enrich_prompts: bool):
    prompt_records = []
    str_users = [str(user) for user in users]

    for path in paths:
        order = [user_id for user_id in str_users if user_id in path]
        prompt = f"Reply timeline based on user IDs: {order}. "
        prompt += f"Potential influence path: {path}. "
        prompt += "User influence and activity levels: "
        for node in path:
            node_profile = profile.get(node, {})
            influence = node_profile.get("# influence ability", "unknown")
            activity = node_profile.get("# active level", "unknown")
            prompt += f"User {node}: influence {influence}, activity {activity}. "
        prompt += "Comments published by each user: "
        for node in path:
            content = extract_key_sentence(user_content.get(node, ""), name_id_dict)
            if enrich_prompts:
                label = sentiment_label(user_content.get(node, ""))
                prompt += f"{node}: \"{content}\" [sentiment: {label}]. "
            else:
                prompt += f"{node}: \"{content}\". "

        if enrich_prompts:
            temporal_summary = format_temporal_gap_summary(path, timestamp_lookup)
            if temporal_summary:
                prompt += f" Temporal gaps along the path: {temporal_summary}. "

        prompt_records.append(
            {
                "path": path,
                "order": order,
                "input": prompt.strip(),
                "output": None,
            }
        )
    return prompt_records


def construct_prompt_dataset(
    graph,
    data,
    profile,
    max_cascade_len: int,
    dense_graph_cutoff: int,
    length_threshold: int,
    path_strategy: str,
    enrich_prompts: bool,
):
    output = []
    name_id_dict = profile_name_to_id(profile)

    for index, cascade_record in enumerate(data):
        users, timestamps, user_content = cascade_content(cascade_record, max_cascade_len)
        cascade_user_ids = [str(user) for user in users]
        cascade_graph = graph.subgraph(cascade_user_ids).copy()
        paths = bfs_single_source_paths(
            cascade_graph,
            str(cascade_record["original user"]),
            dense_graph_cutoff=dense_graph_cutoff,
            length_threshold=length_threshold,
            path_strategy=path_strategy,
        )
        if not paths:
            paths = split_path(cascade_user_ids[:max_cascade_len])

        timestamp_lookup = {str(user): timestamps[idx] for idx, user in enumerate(users[: len(timestamps)])}
        prompt_records = construct_prompt_records(users, name_id_dict, user_content, paths, profile, timestamp_lookup, enrich_prompts)
        output.append(
            {
                "cascade": users,
                "timestamp": timestamps,
                "prompt": prompt_records,
            }
        )
        print(f"constructed prompts for cascade {index}")
    return output


def main():
    args = parse_args()
    paths = dataset_paths(args.base_dir, args.dataset)
    output_path = Path(args.output) if args.output else paths["output"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    path_strategy = args.path_strategy
    if path_strategy == "auto" and args.dataset == "Weibo":
        # Weibo cascades can trigger a combinatorial blow-up with all_simple_paths.
        path_strategy = "shortest"

    graph = create_graph(paths["graph"], paths["cooccurrence"])
    data = load_json(paths["filtered_tweets"])
    profile = load_json(paths["profiles"])
    prompt_data = construct_prompt_dataset(
        graph,
        data,
        profile,
        max_cascade_len=args.max_cascade_len,
        dense_graph_cutoff=args.dense_graph_cutoff,
        length_threshold=args.path_length_threshold,
        path_strategy=path_strategy,
        enrich_prompts=args.enrich_prompts,
    )

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(prompt_data, handle, ensure_ascii=False, indent=2)
    print(f"saved prompts to {output_path}")


if __name__ == "__main__":
    main()
