import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Unified runner for the MILD pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, choices=["News", "Weibo"])
    common.add_argument("--base-dir", default="dataset")
    common.add_argument("--bias-mode", default="binary", choices=["binary", "weighted"])

    subparsers.add_parser("construct-prompts", parents=[common])
    subparsers.add_parser("run-llm", parents=[common])
    subparsers.add_parser("build-bias-att", parents=[common])
    subparsers.add_parser("build-weighted-bias", parents=[common])
    subparsers.add_parser("pretrain", parents=[common])
    subparsers.add_parser("train", parents=[common])
    subparsers.add_parser("evaluate-structure", parents=[common])
    subparsers.add_parser("evaluate-robustness")
    subparsers.add_parser("evaluate-prediction", parents=[common])
    subparsers.add_parser("visualize-results", parents=[common])
    subparsers.add_parser("full-pipeline", parents=[common])

    return parser.parse_args()


def run_module(module_path: str, *args):
    command = [sys.executable, module_path, *args]
    subprocess.run(command, check=True)


def main():
    args = parse_args()
    dataset_args = ["--dataset", args.dataset]
    mode_args = ["--bias_mode", args.bias_mode]
    structure_mode_args = ["--bias-mode", args.bias_mode]

    if args.command == "construct-prompts":
        run_module("Influence_graph_infer/construct_prompt.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "run-llm":
        run_module("Influence_graph_infer/evaluate_prompt.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "build-bias-att":
        run_module("Influence_graph_infer/rawlist2attention.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "build-weighted-bias":
        run_module("build_weighted_bias.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "pretrain":
        run_module("pretrain.py", *dataset_args, *mode_args, "--save_results")
    elif args.command == "train":
        run_module("main.py", *dataset_args, *mode_args, "--save_results")
    elif args.command == "evaluate-structure":
        run_module("evaluate_structure.py", *dataset_args, *structure_mode_args, "--base-dir", args.base_dir)
    elif args.command == "evaluate-robustness":
        raise ValueError("Use `python evaluate_robustness.py --input <file>` for robustness evaluation inputs.")
    elif args.command == "evaluate-prediction":
        run_module("main.py", *dataset_args, *mode_args, "--max_epochs", "0", "--save_results")
    elif args.command == "visualize-results":
        run_module("visualize_results.py", *dataset_args, *structure_mode_args, "--base-dir", args.base_dir)
    elif args.command == "full-pipeline":
        run_module("Influence_graph_infer/construct_prompt.py", *dataset_args, "--base-dir", args.base_dir)
        run_module("Influence_graph_infer/evaluate_prompt.py", *dataset_args, "--base-dir", args.base_dir)
        run_module("Influence_graph_infer/rawlist2attention.py", *dataset_args, "--base-dir", args.base_dir)
        if args.bias_mode == "weighted":
            run_module("build_weighted_bias.py", *dataset_args, "--base-dir", args.base_dir)
        run_module("pretrain.py", *dataset_args, *mode_args, "--save_results")
        run_module("main.py", *dataset_args, *mode_args, "--save_results")
        run_module("evaluate_structure.py", *dataset_args, *structure_mode_args, "--base-dir", args.base_dir)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
