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
    common.add_argument("--pretrain-source", default="train", choices=["train", "biasatt"])

    llm_common = argparse.ArgumentParser(add_help=False)
    llm_common.add_argument("--backend", default=None, choices=["hosted", "local-vllm"])
    llm_common.add_argument("--model", default=None)
    llm_common.add_argument("--base-url", default=None)
    llm_common.add_argument("--api-key", default=None)
    llm_common.add_argument("--temperature", type=float, default=None)
    llm_common.add_argument("--max-output-tokens", type=int, default=None)
    llm_common.add_argument("--request-timeout", type=float, default=None)
    llm_common.add_argument("--save-every", type=int, default=None)
    llm_common.add_argument("--resume", action="store_true")
    llm_common.add_argument("--overwrite", action="store_true")
    llm_common.add_argument("--max-cascades", type=int, default=None)
    llm_common.add_argument("--start-cascade", type=int, default=None)
    llm_common.add_argument("--end-cascade", type=int, default=None)
    llm_common.add_argument("--allow-fallback", action="store_true")
    llm_common.add_argument("--fail-fast", action="store_true")

    subparsers.add_parser("construct-prompts", parents=[common])
    subparsers.add_parser("run-llm", parents=[common, llm_common])
    subparsers.add_parser("run-llm-local", parents=[common, llm_common])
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


def llm_args_from_runner(args, force_backend: str = None):
    resolved_backend = force_backend or args.backend
    forwarded = []

    if resolved_backend:
        forwarded.extend(["--backend", resolved_backend])
    if args.model:
        forwarded.extend(["--model", args.model])
    if args.base_url:
        forwarded.extend(["--base-url", args.base_url])
    if args.api_key:
        forwarded.extend(["--api-key", args.api_key])
    if args.temperature is not None:
        forwarded.extend(["--temperature", str(args.temperature)])
    if args.max_output_tokens is not None:
        forwarded.extend(["--max-output-tokens", str(args.max_output_tokens)])
    if args.request_timeout is not None:
        forwarded.extend(["--request-timeout", str(args.request_timeout)])
    if args.save_every is not None:
        forwarded.extend(["--save-every", str(args.save_every)])
    if args.resume:
        forwarded.append("--resume")
    if args.overwrite:
        forwarded.append("--overwrite")
    if args.max_cascades is not None:
        forwarded.extend(["--max-cascades", str(args.max_cascades)])
    if args.start_cascade is not None:
        forwarded.extend(["--start-cascade", str(args.start_cascade)])
    if args.end_cascade is not None:
        forwarded.extend(["--end-cascade", str(args.end_cascade)])
    if args.allow_fallback:
        forwarded.append("--allow-fallback")
    if args.fail_fast:
        forwarded.append("--fail-fast")
    return forwarded


def main():
    args = parse_args()
    dataset_args = ["--dataset", args.dataset]
    mode_args = ["--bias_mode", args.bias_mode]
    structure_mode_args = ["--bias-mode", args.bias_mode]

    if args.command == "construct-prompts":
        run_module("Influence_graph_infer/construct_prompt.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "run-llm":
        run_module("Influence_graph_infer/evaluate_prompt.py", *dataset_args, "--base-dir", args.base_dir, *llm_args_from_runner(args))
    elif args.command == "run-llm-local":
        run_module(
            "Influence_graph_infer/evaluate_prompt.py",
            *dataset_args,
            "--base-dir",
            args.base_dir,
            *llm_args_from_runner(args, force_backend="local-vllm"),
        )
    elif args.command == "build-bias-att":
        run_module("Influence_graph_infer/rawlist2attention.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "build-weighted-bias":
        run_module("build_weighted_bias.py", *dataset_args, "--base-dir", args.base_dir)
    elif args.command == "pretrain":
        run_module("pretrain.py", *dataset_args, *mode_args, "--pretrain_source", args.pretrain_source, "--save_results")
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
        run_module("Influence_graph_infer/evaluate_prompt.py", *dataset_args, "--base-dir", args.base_dir, *llm_args_from_runner(args))
        run_module("Influence_graph_infer/rawlist2attention.py", *dataset_args, "--base-dir", args.base_dir)
        if args.bias_mode == "weighted":
            run_module("build_weighted_bias.py", *dataset_args, "--base-dir", args.base_dir)
        run_module("pretrain.py", *dataset_args, *mode_args, "--pretrain_source", args.pretrain_source, "--save_results")
        run_module("main.py", *dataset_args, *mode_args, "--save_results")
        run_module("evaluate_structure.py", *dataset_args, *structure_mode_args, "--base-dir", args.base_dir)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
