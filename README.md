# MILD Repository Guide

This repository implements **MILD**, a diffusion prediction framework for social cascades.

The project has two connected goals:

1. **Infer an explainable diffusion influence graph** for each cascade.
2. **Use that graph to improve next-user diffusion prediction**.

In simple terms, the code tries to answer:

- who likely influenced whom inside a repost/reply cascade,
- and whether that inferred structure helps predict future participants better than using only the raw social graph.

## What the Project Does

The implementation works in two stages.

### Stage 1: Build a diffusion influence graph

For each cascade, the repository:

- reads the social graph,
- reads participant order and timestamps,
- reads user profile information,
- reads user comments/content,
- constructs candidate diffusion paths,
- builds prompts for an LLM,
- asks the LLM to infer directed influence pairs,
- merges those pairs into a cascade-level influence graph.

That graph is stored as `bias_att` edges inside `cascade_biasatt.json`.

### Stage 2: Use the influence graph for prediction

The downstream model:

- embeds users,
- encodes the social network with a GAT layer,
- encodes cascade sequences with a Transformer-style block,
- injects the inferred influence graph as an additive attention bias,
- predicts the next user at every step of the cascade.

So the full idea is:

- infer an explainable graph offline,
- use it online as structural guidance for diffusion prediction.

## Repository Structure

### Core training and inference

- `pretrain.py`
  - pretrains the graph + cascade model on plain cascade sequences
- `main.py`
  - fine-tunes and evaluates the model using `bias_att`
- `model.py`
  - top-level `MILD` model
- `module.py`
  - graph encoder and cascade encoder
- `TrmBlock.py`
  - custom Transformer block with additive influence bias
- `dataLoader.py`
  - data loading, temporal splitting, masks, attention-bias matrix construction

### Influence graph construction

- `Influence_graph_infer/construct_prompt.py`
  - builds prompts from graph, user profiles, timestamps, and comments
- `Influence_graph_infer/evaluate_prompt.py`
  - sends prompts to the LLM and stores raw outputs
- `Influence_graph_infer/rawlist2attention.py`
  - converts raw prompt outputs into final `bias_att` edges

### Evaluation

- `evaluate_structure.py`
  - evaluates the inferred influence graph structure
- `evaluate_robustness.py`
  - evaluates robustness from real/fake path influence scores

### Runner and config

- `runner.py`
  - unified command runner for the pipeline
- `utils/config.py`
  - CLI arguments, dataset paths, device setup, deterministic seed setup
- `utils/Metric.py`
  - `Hit@K` and `MAP@K`
- `utils/Optim.py`
  - AdamW + cosine warmup scheduler

### Data and checkpoints

- `dataset/News/`
- `dataset/Weibo/`
- `checkpoint/`

## Data Files

Each dataset directory contains the files needed by the implementation.

### Input data

- `graph.txt`
  - directed social graph edges
- `cooccurance_edges.txt`
  - extra co-occurrence edges used during prompt/path construction
- `filtered_tweets.json`
  - original cascade content, timestamps, and user text
- `augmented_user_profile.json`
  - user profiles plus derived influence/activity levels
- `gt.json`
  - ground-truth influence edges for structure evaluation
- `cascade_train.json`
  - plain cascade sequences for pretraining

### Generated / model-ready data

- `prompt/our_path_w_all.json`
  - prompt file built from the raw cascade data
- `prompt/prompt_with_outputs.json`
  - prompt file after LLM outputs have been added
- `cascade_biasatt.json`
  - final model-ready cascade file containing:
    - `cascade`
    - `timestamp`
    - `prompt`
    - `bias_att`
    - `gt`

## Installation

Use **Python 3.10+**.

### Model-only dependencies

Install these if you only want to run pretraining, fine-tuning, and evaluation:

```bash
pip install -r requirements.txt
```

`requirements.txt` contains:

- `numpy==1.26.4`
- `networkx==3.4.2`
- `scikit-learn==1.6.1`
- `torch==2.4.0`
- `torch-geometric==2.6.1`

### Full pipeline dependencies

Install these if you also want to run prompt construction and LLM inference:

```bash
pip install -r requirements-llm.txt
```

This includes the model dependencies plus:

- `openai`
- `pandas`
- `matplotlib`
- `textrank4zh`

## Prompt Construction Compatibility Note

`textrank4zh` still uses the older `networkx.from_numpy_matrix` API, which was removed in `networkx` 3.x.

This repository now includes a compatibility shim in
`Influence_graph_infer/construct_prompt.py`, so prompt construction works with newer `networkx` versions too.

## No-API Workflow

If you want to run the project without any OpenAI API calls, you can use the precomputed
`cascade_biasatt.json` files already included in the dataset folders.

This is the safest option when:

- you do not want billing risk,
- you only need the downstream MILD model and evaluation,
- you want reproducible results for a report or mini-project demo.

What this skips:

- prompt construction for new cascades,
- LLM inference over prompts,
- rebuilding `bias_att` from fresh model outputs.

What this still lets you do:

- pretrain the model,
- fine-tune the model with the shipped influence graph,
- evaluate structure quality,
- generate visualizations for your report.

### Direct script order without API calls

For News:

```bash
python pretrain.py --dataset News --save_results
python main.py --dataset News --save_results
python evaluate_structure.py --dataset News
python visualize_results.py --dataset News
```

For Weibo:

```bash
python pretrain.py --dataset Weibo --save_results
python main.py --dataset Weibo --save_results
python evaluate_structure.py --dataset Weibo
python visualize_results.py --dataset Weibo
```

Generated files:

- `dataset/<DATASET>/prediction_metrics.json`
- `dataset/<DATASET>/structure_metrics.json`
- `dataset/<DATASET>/figures/prediction_metrics.png`
- `dataset/<DATASET>/figures/structure_metrics.png`

If you only need evaluation and figures from an existing checkpoint, you can skip pretraining and run:

```bash
python main.py --dataset News --save_results
python evaluate_structure.py --dataset News
python visualize_results.py --dataset News
```

## Weighted Influence Bias Workflow

This repository now supports an offline improved MILD variant that preserves the original
four factors and upgrades the binary `bias_att` graph into a weighted influence bias.
The goal is not to replace the original MILD formulation, but to extend it with
interpretable edge-strength modeling that does not require any new API calls.

### Original factors preserved

The weighted variant explicitly keeps the four original MILD cues:

- timeline order
  - still acts as a hard causal constraint because a later user cannot influence an earlier one
- potential influence path
  - still comes from the original `bias_att` candidate edges shipped with the repository
- user influence and activity profile
  - reused through offline profile-derived weighting
- user reply content
  - reused through offline text-derived features

In other words, the weighted model preserves the original MILD graph structure and
changes how strongly each already-inferred edge contributes inside the attention bias.

### Novel contribution

The main contribution of this extension is an offline, interpretable, and reproducible
weighted influence bias:

- it preserves the original LLM-derived edge set rather than inferring a completely new graph
- it enriches every existing edge with explicit temporal, textual, and profile-aware signals
- it remains fully runnable without any further OpenAI API usage
- it enables direct binary-vs-weighted comparisons on both prediction and structure metrics

This makes the extension suitable for an academic mini-project because it adds a
clear methodological improvement while keeping the original MILD pipeline intact.

### Method overview

The new script `build_weighted_bias.py` reads:

- `dataset/<DATASET>/cascade_biasatt.json`
- `dataset/<DATASET>/filtered_tweets.json`
- `dataset/<DATASET>/augmented_user_profile.json`

and writes:

- `dataset/<DATASET>/cascade_biasatt_weighted.json`

Each output record preserves:

- `cascade`
- `timestamp`
- `prompt`
- `bias_att`
- `gt`

and adds:

- `bias_att_weighted`
- `bias_metadata`

Each weighted edge stores:

- `src`
- `tgt`
- `weight`
- `features`

The candidate edge set is restricted to the original `bias_att` edges. In v1, the
weighted model does not add new candidate edges; it only reweights the existing ones.

### Weighted edge factors

For every directed edge `src -> tgt` already present in `bias_att`, the repository
computes the following feature values.

#### 1. `topology_prior`

- value: always `1.0`
- role: preserve the original MILD structural prior

This factor ensures that the weighted model remains anchored to the original inferred
edge set rather than drifting away from the base graph.

#### 2. `temporal_gap_score`

- source: user timestamps inside the cascade
- intuition: earlier reactions that happen closer in time are often more likely to reflect influence

Let:

- `delta_seconds = timestamp(tgt) - timestamp(src)`
- `max_positive_delta = max(timestamp) - min(timestamp)` within the cascade

Then:

- if `delta_seconds <= 0`, `temporal_gap_score = 0`
- otherwise:
  - `temporal_gap_score = 1 - log(1 + delta_seconds) / log(1 + max_positive_delta)`

This inverse log scaling gives higher scores to short delays and lower scores to very
long delays while keeping the result within `[0, 1]`.

#### 3. `sentiment_alignment_score`

- source: user comment text
- intuition: users with similarly aligned reactions may be more likely to participate
  in the same diffusion thread

The implementation uses a lightweight rule-based sentiment polarity function:

- positive lexicon terms such as support/agreement words increase polarity
- negative lexicon terms such as opposition/anger words decrease polarity
- repost markers add a small positive offset
- the polarity is clipped to `[-1, 1]`

For two users:

- `alignment = 1 - abs(polarity(src) - polarity(tgt)) / 2`

This gives:

- `1.0` when both users have identical polarity
- smaller values when their polarity differs

This is intentionally lightweight and transparent rather than LLM-based.

#### 4. `content_similarity_score`

- source: user comment text
- intuition: lexical overlap can indicate similar topic focus or direct response linkage

The implementation:

- tokenizes text with `jieba`
- removes trivial punctuation and empty tokens
- converts tokens to sets
- computes Jaccard similarity:
  - `|A intersect B| / |A union B|`

If either side has no usable tokens, the score becomes `0`.

#### 5. `profile_affinity_score`

- source: `augmented_user_profile.json`
- intuition: users with higher influence ability and activity level may contribute more
  strongly to diffusion

The profile categories are mapped to ordinal normalized values:

- `low -> 0.00`
- `relatively low -> 0.25`
- `medium -> 0.50`
- `relatively high -> 0.75`
- `high -> 1.00`

For each source user:

- `profile_affinity_score = (influence_ability + active_level) / 2`

If a profile value is missing or unknown, the implementation defaults to `0.5`.

### Final weighted fusion

After computing the per-edge features, the final edge weight is:

- `weight = 0.35 * topology_prior`
- `+ 0.30 * temporal_gap_score`
- `+ 0.20 * sentiment_alignment_score`
- `+ 0.10 * content_similarity_score`
- `+ 0.05 * profile_affinity_score`

The final value is clamped to `[0, 1]`.

These coefficients intentionally keep the original MILD structure dominant while still
allowing temporal, textual, and profile-aware refinements to influence the final bias.

### What the feature contribution plot means

The figure `weighted_feature_contribution.png` is best interpreted as a feature-signal
summary rather than a learned attribution map.

It shows the average per-edge feature values stored in `bias_att_weighted`, not a
post-hoc explanation from the neural model.

That means:

- a high `topology_prior` value is expected because it is fixed to `1.0`
- a high `temporal_gap_score` indicates many edges connect users who act close in time
- a high `sentiment_alignment_score` indicates users often react with similar polarity
- a low `content_similarity_score` indicates little lexical overlap between connected users
- a high `profile_affinity_score` indicates many source users have moderate-to-high
  influence/activity labels

In a report, this figure should be described as:

- average feature strength
- feature signal distribution
- or weighted-bias feature profile

It should not be described as a trained causal contribution estimate.

### Academic interpretation

This extension supports the following research-style framing:

- baseline MILD uses binary inferred influence edges
- the proposed method preserves the same edge set but models edge strength explicitly
- the weighted bias allows us to test whether interpretable offline signals improve
  downstream diffusion prediction without changing the original candidate graph

This is useful academically because it separates two questions:

1. Is the inferred edge set reasonable?
2. Given that edge set, does weighting the edges improve prediction or structure?

### Recommended experimental protocol

For a clean comparison, run both:

- binary MILD
- weighted MILD

and report:

- `Hit@K`
- `MAP@K`
- diffusion pathway accuracy
- key interaction accuracy
- graph distance statistics

This makes it possible to discuss:

- prediction quality
- structural faithfulness
- dataset-specific behavior

### Build weighted influence edges

```bash
python build_weighted_bias.py --dataset News
```

Output:

- `dataset/<DATASET>/cascade_biasatt_weighted.json`

### Train baseline binary MILD

```bash
python pretrain.py --dataset News --bias_mode binary --save_results
python main.py --dataset News --bias_mode binary --save_results
python evaluate_structure.py --dataset News --bias-mode binary
```

Outputs:

- `dataset/<DATASET>/prediction_metrics_binary.json`
- `dataset/<DATASET>/structure_metrics_binary.json`

### Train weighted MILD

```bash
python pretrain.py --dataset News --bias_mode weighted --save_results
python main.py --dataset News --bias_mode weighted --save_results
python evaluate_structure.py --dataset News --bias-mode weighted
```

Outputs:

- `dataset/<DATASET>/prediction_metrics_weighted.json`
- `dataset/<DATASET>/structure_metrics_weighted.json`

### Generate comparison figures

```bash
python visualize_results.py --dataset News --compare-bias-modes
```

This generates:

- `prediction_comparison_binary_vs_weighted.png`
- `structure_comparison_binary_vs_weighted.png`
- `weighted_feature_contribution.png`

### Limitations and future work

The current implementation is intentionally conservative.

- It reweights only the original `bias_att` edges and does not propose new candidate edges.
- Sentiment is rule-based, so it is transparent and cheap but not deeply semantic.
- Content similarity is lexical rather than embedding-based.
- The same fusion weights are used across datasets, so the method may behave differently
  on News and Weibo.

Natural future extensions would be:

- dataset-specific coefficient tuning
- stance-aware or embedding-based semantic similarity
- learning the fusion weights automatically
- expanding from edge reweighting to candidate edge discovery

## How to Run the Project

There are two ways to run the repository:

1. run individual scripts directly,
2. use `runner.py`.

---

## Option 1: Run Individual Files

### A. Construct prompts

This step reads graph data, cascade content, and profiles, then creates prompt files.

```bash
python Influence_graph_infer/construct_prompt.py --dataset News
```

For Weibo:

```bash
python Influence_graph_infer/construct_prompt.py --dataset Weibo
```

Output:

- `dataset/<DATASET>/prompt/our_path_w_all.json`

### B. Run LLM inference

Set your API key first.

PowerShell:

```powershell
$env:OPENAI_API_KEY="your_key_here"
```

Then run:

```bash
python Influence_graph_infer/evaluate_prompt.py --dataset News
```

Output:

- `dataset/<DATASET>/prompt/prompt_with_outputs.json`

### C. Build `bias_att` edges

Convert raw LLM outputs into the final cascade file used by training.

```bash
python Influence_graph_infer/rawlist2attention.py --dataset News
```

Output:

- `dataset/<DATASET>/cascade_biasatt.json`

### D. Pretrain the model

This trains the base graph + cascade predictor before fine-tuning with influence bias.

```bash
python pretrain.py --dataset News
```

Output:

- pretrained checkpoint in `checkpoint/News.bin`

### E. Fine-tune and evaluate the full model

This loads `cascade_biasatt.json`, injects the influence graph into attention, and evaluates prediction quality.

```bash
python main.py --dataset News
```

Output:

- fine-tuned checkpoint in `checkpoint/News_finetuned.bin`
- optional metrics JSON if `--save_results` is used

### F. Evaluate the influence graph structure

This measures how well the inferred graph matches structural targets.

```bash
python evaluate_structure.py --dataset News
```

Output:

- `dataset/<DATASET>/structure_metrics.json`

### G. Evaluate robustness

If you have a JSON file containing real/fake path influence scores:

```bash
python evaluate_robustness.py --input path_to_real_fake_scores.json
```

---

## Option 2: Use the Unified Runner

### Construct prompts

```bash
python runner.py construct-prompts --dataset News
```

### Run LLM inference

```bash
python runner.py run-llm --dataset News
```

### Build bias attention

```bash
python runner.py build-bias-att --dataset News
```

### Pretrain

```bash
python runner.py pretrain --dataset News
```

### Train / fine-tune

```bash
python runner.py train --dataset News
```

### Evaluate structure

```bash
python runner.py evaluate-structure --dataset News
```

### Visualize saved metrics

```bash
python runner.py visualize-results --dataset News
```

### Build weighted bias

```bash
python runner.py build-weighted-bias --dataset News
```

### Full end-to-end pipeline

```bash
python runner.py full-pipeline --dataset News
```

## Typical End-to-End Workflow

If you want to run the complete implementation from raw data to final model outputs, use this order:

1. install dependencies
2. construct prompts
3. run LLM inference
4. build `cascade_biasatt.json`
5. pretrain
6. fine-tune
7. evaluate structure

Example:

```bash
python Influence_graph_infer/construct_prompt.py --dataset News
python Influence_graph_infer/evaluate_prompt.py --dataset News
python Influence_graph_infer/rawlist2attention.py --dataset News
python pretrain.py --dataset News --save_results
python main.py --dataset News --save_results
python evaluate_structure.py --dataset News
python visualize_results.py --dataset News
```

## Important CLI Arguments

These are the most useful runtime options exposed by the implementation.

### General

- `--dataset`
  - `News` or `Weibo`
- `--device`
  - for example: `cpu`, `cuda`, `cuda:0`
- `--seed`
  - random seed for reproducibility

### Model

- `--dim`
  - user embedding dimension
- `--n_heads`
  - number of attention heads
- `--alpha`
  - strength of the influence bias in attention logits
- `--biasAttn`
  - whether to use `bias_att`

### Training

- `--max_epochs`
- `--batch_size`
- `--val_batch_size`
- `--test_batch_size`
- `--learning_rate`
- `--early_stop_patience`
- `--split_ratio`
  - temporal split ratio for train/val/test

### Saving results

- `--save_results`
  - writes metrics JSON outputs

## What the Main Outputs Mean

### Training outputs

`pretrain.py` and `main.py` print:

- per-epoch loss,
- validation metrics,
- final test metrics.

Prediction metrics are:

- `Hit@10`, `Hit@50`, `Hit@100`
- `MAP@10`, `MAP@50`, `MAP@100`

### Structure outputs

`evaluate_structure.py` writes:

- `diffusion_pathway_accuracy`
- `key_interaction_accuracy`
- `graph_distance`
- `num_records`

These are meant to describe the quality of the inferred influence graph itself.

## Notes for Running

- The project is designed primarily for GPU use, especially for training.
- CPU execution is supported at code level now, but large runs will be slow.
- `torch-geometric` must be installed to run model training or graph loading.
- The LLM stage requires valid API access.
- If you already have `cascade_biasatt.json`, you can skip the prompt construction and LLM steps and directly run:

```bash
python pretrain.py --dataset News
python main.py --dataset News
```

## Recommended Starting Point

If your goal is just to verify the implementation quickly:

1. install dependencies,
2. confirm `dataset/<DATASET>/cascade_biasatt.json` exists,
3. run:

```bash
python pretrain.py --dataset News
python main.py --dataset News
python evaluate_structure.py --dataset News
```

If your goal is to execute the full explainable pipeline:

```bash
python runner.py full-pipeline --dataset News
```

## First Successful Run Checklist

Use this checklist to confirm the repository is ready before starting longer experiments.

### Environment

- Python 3.10+ is active
- the correct virtual environment is activated
- `pip install -r requirements.txt` completed successfully
- if running the LLM pipeline, `pip install -r requirements-llm.txt` completed successfully
- `torch` imports correctly
- `torch_geometric` imports correctly

Quick check:

```bash
python -c "import torch; import torch_geometric; print(torch.__version__)"
```

### Data

- `dataset/News/graph.txt` exists
- `dataset/News/cascade_train.json` exists
- `dataset/News/cascade_biasatt.json` exists if you want to skip the LLM stage
- if running the full pipeline:
  - `filtered_tweets.json` exists
  - `augmented_user_profile.json` exists
  - `gt.json` exists

### LLM setup

- `OPENAI_API_KEY` is set if running `evaluate_prompt.py`
- API access is available from the machine

Quick PowerShell check:

```powershell
echo $env:OPENAI_API_KEY
```

### Model run check

Run the pretraining script:

```bash
python pretrain.py --dataset News
```

A successful run should:

- start training without import errors
- print epoch progress and loss
- write a checkpoint to `checkpoint/News.bin`

Then run the main training/evaluation script:

```bash
python main.py --dataset News
```

A successful run should:

- load the checkpoint
- print initial metrics
- run training/validation epochs
- write `checkpoint/News_finetuned.bin`

### Structure evaluation check

Run:

```bash
python evaluate_structure.py --dataset News
```

A successful run should:

- print a JSON summary
- write `dataset/News/structure_metrics.json`

### Full pipeline check

If you want one final end-to-end confirmation:

```bash
python runner.py full-pipeline --dataset News
```

That run is successful if:

- prompts are created
- LLM outputs are written
- `cascade_biasatt.json` is generated
- pretraining finishes
- fine-tuning finishes
- structure metrics are saved
