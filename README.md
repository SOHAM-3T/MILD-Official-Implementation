# Make Information Diffusion Explainable: MILD Repository Guide

This repository contains a cleaned implementation of **MILD** from the paper **"Make Information Diffusion Explainable: LLM-based Causal Framework for Diffusion Prediction"**.

The paper proposes a two-stage idea:

1. Use an LLM to infer **who influences whom** inside each cascade.
2. Inject the inferred influence graph into a downstream diffusion predictor to improve next-user prediction.

This README focuses on two things:

- what the **paper** says MILD does,
- what this **repository actually implements**.

The two are closely related, but they are not identical in every detail.

![framework](./figs/framework.svg)

## 1. Repository Summary

At a high level, the repository implements:

- an **LLM-driven influence graph derivation pipeline** in `Influence_graph_infer/`,
- a **graph + cascade neural predictor** built with PyTorch and PyTorch Geometric,
- a **pretraining stage** without LLM influence bias,
- a **fine-tuning / evaluation stage** that uses precomputed influence edges stored in `cascade_biasatt.json`.

The central implementation idea is:

- each cascade is a sequence of users,
- the repository builds a binary influence matrix `bias_att` from LLM-inferred directed user pairs,
- that matrix is used as an **attention bias** inside the Transformer-style cascade encoder.

## 2. Paper Idea in Plain Language

The paper argues that existing diffusion prediction models usually learn from:

- the social network structure,
- the temporal order of cascade participants.

But they often do **not explicitly model the real diffusion influence path** inside a cascade. In other words, they do not answer:

> Which earlier participant actually influenced this later participant?

To address that, the paper introduces **MILD**:

- build candidate diffusion paths from the social graph,
- collect four factors for each path:
  - potential diffusion paths,
  - temporal order,
  - user influence/activity levels,
  - comment content,
- ask an LLM to infer directed influence pairs,
- merge those pairs into a **diffusion influence graph** `G_I`,
- use `G_I` as an explicit structured signal for prediction.

In the paper's causal framing:

- `C` = observed cascade,
- `Z` = inferred diffusion influence graph,
- `Y` = downstream prediction target.

So the pipeline is:

- `C -> Z`: derive explainable influence structure,
- `Z -> Y`: use that structure to improve prediction.

## 3. Repository Layout

### Core training / inference files

- `main.py`: fine-tuning and evaluation using `cascade_biasatt.json`
- `pretrain.py`: pretraining using `cascade_train.json`
- `model.py`: top-level `MILD` model
- `module.py`: graph encoder and cascade encoder
- `TrmBlock.py`: custom Transformer block and positional embedding
- `dataLoader.py`: dataset loading, attention-bias matrix construction, sequence masks

### Utility files

- `utils/config.py`: arguments, dataset paths, device setup
- `utils/Metric.py`: `Hit@K` and `MAP@K`
- `utils/Optim.py`: AdamW + cosine schedule with warmup

### Influence graph derivation

- `Influence_graph_infer/construct_prompt.py`: build prompts from graph, user profiles, and cascades
- `Influence_graph_infer/evaluate_prompt.py`: query GPT-4o and collect influence pairs
- `Influence_graph_infer/rawlist2attention.py`: attempt to clean and merge raw outputs

### Data and artifacts

- `dataset/News/`
- `dataset/Weibo/`
- `checkpoint/`
- `Make Information Diffusion Explainable.pdf`

## 4. End-to-End Implementation Flow

The repository's practical workflow is:

### Stage A. Prepare an influence graph per cascade

The influence derivation pipeline uses:

- `graph.txt`
- `cooccurance_edges.txt`
- `filtered_tweets.json`
- `augmented_user_profile.json`

and produces prompt-oriented or influence-oriented outputs such as:

- `prompt/our_path_w_all.json`
- `cascade_biasatt.json`

### Stage B. Pretrain the predictor

`pretrain.py` trains on `cascade_train.json`, which contains cascade sequences but no `bias_att`.

This stage learns a baseline graph + sequence model before influence bias is introduced.

### Stage C. Fine-tune / evaluate with LLM-derived influence

`main.py` loads:

- the pretrained checkpoint from `checkpoint/{dataset}.bin`,
- the social graph from `graph.txt`,
- the cascade data from `cascade_biasatt.json`.

Then it converts each cascade's `bias_att` edges into an attention matrix and injects that matrix into the cascade encoder.

## 5. Paper-to-Code Mapping

This section maps the major paper concepts to the actual implementation.

### 5.1 Social graph encoder

Paper idea:

- learn user representations from the social network before modeling cascade dynamics.

Implementation:

- `model.py` creates an embedding table `self.Embed`
- `module.py` defines `GraphEncoder`
- `GraphEncoder` uses a single `GATConv` layer followed by batch normalization

Interpretation:

- every user ID gets a learned embedding,
- the social graph propagates information across connected users,
- those graph-refined embeddings are later used inside the cascade sequence model.

### 5.2 Cascade encoder

Paper idea:

- use a self-attention style module to model participant order and key dependencies within the cascade.

Implementation:

- `module.py` defines `CascadeEncoder`
- `TrmBlock.py` defines `TrmEncoder`
- positional embeddings are added through `PositionEmbedding`

Interpretation:

- the cascade is treated as an ordered sequence of user IDs,
- each user ID is replaced with its graph-refined embedding,
- a Transformer-style attention block models which earlier positions matter for predicting later users.

### 5.3 Influence graph injection

Paper idea:

- inject the diffusion influence graph adjacency matrix `A_I` into attention so that likely influencers receive higher attention.

Implementation:

- `dataLoader.py` builds an attention matrix from `bias_att`
- if the LLM predicts `[src, tgt]`, the code sets `attn_matrix[target_position, src_position] = 1`
- `TrmBlock.py` uses this matrix as `attn_bias`

Interpretation:

- the attention bias is aligned to the cascade positions, not to global user IDs,
- the matrix says which **earlier participant positions** may influence which **later participant positions**,
- the cascade encoder then mixes this structural prior with learned attention.

### 5.4 Prediction objective

Paper idea:

- predict future cascade participants.

Implementation:

- `model.py` applies a linear layer from hidden state to all users
- `dataLoader.py` shifts the cascade:
  - input sequence = cascade without last user,
  - label sequence = cascade without first user
- `dataLoader.py` also builds a mask to prevent predicting:
  - padding token `0`,
  - previously seen users in the same prefix

Interpretation:

- the task is **next-user prediction at every timestep**,
- the model learns from all prefixes in a cascade, not only from the final prefix.

## 6. What Each Main File Actually Does

### `model.py`

Defines the top-level `MILD` model:

- embedding lookup for users,
- graph encoder over all users,
- cascade encoder over participants in a cascade,
- linear projection to user vocabulary for prediction.

Important behavior:

- if `preEmbedding=False`, the model uses the trainable embedding table directly.
- if `preEmbedding=True`, the code tries to call `self.project(user_embedding)`, but `self.project` is not defined in the class. So the pre-embedding branch is currently incomplete.

### `module.py`

Contains two modules:

- `GraphEncoder`
- `CascadeEncoder`

`GraphEncoder` is simple:

- one `GATConv`
- one batch norm

`CascadeEncoder`:

- adds position embeddings,
- optionally uses `attn_bias`,
- calls the custom `TrmEncoder`.

### `TrmBlock.py`

Implements the custom attention block.

Main details:

- creates `Q`, `K`, and `V` with learned projection matrices,
- uses a causal upper-triangular mask so future users cannot influence earlier positions,
- optionally masks random attention entries when `attn_mask_rate > 0`,
- mixes learned attention with `attn_bias`.

Important detail:

- the paper presents an additive formula of the form `softmax(QK/sqrt(d') + M + alpha A_I)`.
- the code actually computes `softmax(QK) + softmax(attn_bias)` after masking.

So the implementation follows the same intuition, but not the exact same formula.

### `dataLoader.py`

This file is crucial for understanding the actual behavior.

It provides:

- dataset loading,
- pretraining and fine-tuning dataloaders,
- sequence padding,
- mask creation,
- social graph loading,
- construction of the influence bias matrix.

Most important functions:

- `CascadeData.__getitem__`:
  - loads one cascade,
  - truncates to `max_len + 1`,
  - builds its `bias` matrix.
- `process_batch`:
  - splits into model input and label,
  - creates pad mask,
  - creates "previously seen user" mask.
- `get_attn_matrix`:
  - converts `bias_att` edge list into a dense `max_len x max_len` matrix.

### `pretrain.py`

This stage uses:

- training data from `cascade_train.json`
- validation/testing data from `cascade_biasatt.json`

This means:

- the training half of pretraining does **not** have LLM-derived influence edges,
- but the validation set can still include them because `cascade_biasatt.json` contains `bias_att`.

The stage saves a checkpoint to `checkpoint/{dataset}.bin`.

### `main.py`

This stage:

- loads the checkpoint if it exists,
- loads `cascade_biasatt.json`,
- randomly splits it into train and test subsets,
- fine-tunes the model,
- reports `Hit@K` and `MAP@K`.

This is the repository's main runnable stage for testing the LLM-enhanced model.

## 7. Data Files and Their Meaning

### `graph.txt`

- directed user-user relations
- loaded into a PyTorch Geometric `Data` object
- used by the graph encoder

### `cooccurance_edges.txt`

- additional topical/content edges
- used only by the influence-graph prompt construction scripts

### `filtered_tweets.json`

Contains raw cascade content:

- original user,
- post time,
- post content,
- cascade participants,
- participant timestamps,
- participant text content.

This file is used when constructing prompts for the LLM.

### `augmented_user_profile.json`

Contains user profile fields plus derived buckets:

- `# influence ability`
- `# active level`

These two derived fields correspond directly to one of the paper's four key factors.

### `prompt/our_path_w_all.json`

Contains prompt-ready data per cascade:

- full cascade participant list,
- timestamp sequence,
- a list of prompts built from candidate paths.

Each prompt combines:

- timeline order,
- candidate path,
- user influence/activity descriptors,
- key comment text.

### `gt.json`

Ground-truth diffusion edges for evaluation.

These are extracted from reply-style interaction traces and are used to evaluate how well the inferred influence graph matches observable propagation pathways.

### `cascade_train.json`

Plain cascade data for pretraining:

- `cascade`
- `timestamp`

No influence graph is required here.

### `cascade_biasatt.json`

This is the most important ready-to-use file for the released implementation.

It typically contains:

- `cascade`
- `timestamp`
- `prompt`
- `bias_att`
- `gt`

Meaning:

- `prompt` stores the prompt input and often the model output for path-level influence inference,
- `bias_att` is the merged cascade-level influence edge list used by the predictor,
- `gt` is the ground-truth edge list for diffusion structure evaluation.

## 8. How Influence Prompts Are Built

The paper says MILD integrates four key factors:

1. potential diffusion paths,
2. temporal order,
3. user profiles,
4. comments.

That is exactly what `Influence_graph_infer/construct_prompt.py` is trying to do.

### Candidate path construction

The script:

- builds a directed graph from `graph.txt` and `cooccurance_edges.txt`,
- extracts the subgraph containing users in the cascade,
- uses BFS to obtain short paths from the source,
- optionally expands with all simple paths or all shortest paths for longer cases.

This is the repository's approximation of the paper's diffusion path search procedure.

### User profile integration

The prompt includes, per user:

- influence level,
- activity level.

These are inserted directly into the prompt string.

### Comment integration

The script performs TextRank-based key sentence extraction:

- long repost text is shortened,
- `@username` style mentions are mapped back to user IDs when possible,
- the result is embedded into the prompt as a compressed comment summary.

### Prompt format

The released repository uses a Chinese prompt template very similar to the paper appendix.

It tells the LLM:

- infer all possible influence pairs,
- obey chronological order,
- only return user ID pairs,
- use list format like `[[u1, u2], ...]`.

## 9. How LLM Outputs Become Model Inputs

`Influence_graph_infer/evaluate_prompt.py` queries GPT-4o for each path-level prompt.

For each cascade:

- many path-level prompts are evaluated,
- each path returns a list of directed edges,
- the script merges unique edges across prompts,
- the merged list is stored as `bias_att`.

Later, `dataLoader.py` transforms `bias_att` into a dense matrix aligned with cascade positions.

That matrix is what the model actually consumes.

So there are three levels of representation:

1. path-level prompt text,
2. path-level predicted edge lists,
3. merged cascade-level attention bias matrix.

## 10. Training Objective and Metrics

### Objective

The model uses cross-entropy over the full user set:

- each timestep predicts the next participant,
- padding positions are ignored,
- already seen users are masked out with `-inf`.

This means the model is doing autoregressive next-user prediction across the observed cascade.

### Metrics

`utils/Metric.py` computes:

- `Hit@10`, `Hit@50`, `Hit@100`
- `MAP@10`, `MAP@50`, `MAP@100`

The implementation treats each valid timestep as a prediction example and averages scores over all valid next-user targets.

## 11. What Is Different Between the Paper and the Implementation

This is the most important section if your goal is to understand the repository deeply.

### 11.1 Exact attention formula is simplified

Paper:

- presents an additive attention-logit formulation with a temperature factor `alpha`.

Implementation:

- does **not** expose `alpha`,
- does **not** add the raw adjacency matrix directly to the attention logits in the exact paper form,
- instead combines `softmax(QK)` and `softmax(attn_bias)`.

Meaning:

- same intuition,
- different exact math.

### 11.2 The released `main.py` split differs from the paper's reported split

Paper:

- describes dataset splitting by time, typically `8:1:1`.

Implementation:

- `main.py` uses `random_split(dataset, [0.5, 0.5])` on `cascade_biasatt.json`.

Meaning:

- the executable fine-tuning flow in the repo is not the same as the paper's final reported experimental protocol.

### 11.3 The released implementation depends on precomputed LLM outputs

Paper:

- describes the full `C -> Z -> Y` pipeline.

Implementation:

- the main runnable downstream model expects `cascade_biasatt.json` to already exist,
- so the LLM reasoning is effectively treated as a preprocessing stage.

Meaning:

- the released repo is best understood as:
  - prompt generation,
  - optional LLM querying,
  - then a standard neural training stage over precomputed influence edges.

### 11.4 Some influence scripts are stale or hardcoded

There are a few mismatches inside `Influence_graph_infer/`:

- `construct_prompt.py` uses `'/t'` instead of `'\t'` when splitting edge files.
- `construct_prompt.py` is hardcoded to `dataset/Weibo/...` in `main()`.
- `rawlist2attention.py` expects a `response` field, while `evaluate_prompt.py` stores prompt results under `prompt -> [{input, output}]`.

Meaning:

- the influence derivation scripts communicate the intended pipeline clearly,
- but they are not fully polished as a turn-key, one-command reproduction pipeline.

### 11.5 Some optional branches are incomplete

Examples:

- `model.py` references `self.project` when `preEmbedding=True`, but `self.project` is undefined.
- `CascadeEncoder.forward(..., return_attention=True)` expects a return path from `TrmEncoder` that is not actually implemented.

Meaning:

- the default path works,
- some optional analysis/debug branches are unfinished.

### 11.6 GPU assumptions are stronger than the paper text suggests

Several files call `.cuda()` directly instead of consistently respecting `args.device`.

Meaning:

- the current repo is effectively GPU-first,
- CPU-only execution would require code cleanup.

## 12. Known Practical Limitations of the Released Code

If you want to run or extend the repo, keep these in mind:

- the main training path is GPU-oriented,
- exact paper reproduction is not guaranteed by the current scripts,
- the influence derivation stage requires API access and script cleanup,
- some hardcoded dataset references must be generalized before reuse,
- some defaults in the original README were inaccurate:
  - `dim` is `256` in code, not `64`,
  - there is no configurable `gnn_layers` argument in the released implementation.

## 13. What the Released Artifacts Suggest

From the shipped files:

- the repository already includes **precomputed prompts and influence edges**,
- so the most reliable downstream experiment is to use the provided `cascade_biasatt.json`,
- the main novelty stored in the artifacts is not only the model, but also the **LLM-derived structural supervision**.

In other words, the repository operationalizes the paper as:

- infer explainable diffusion edges offline,
- use them as an inductive bias for prediction.

## 14. Running the Repository

### Requirements

- Python 3.10+
- PyTorch 2.4.0
- PyTorch Geometric 2.6.1
- NumPy 1.26.4
- networkx 3.4.2
- scikit-learn 1.6.1

Additional packages are needed for the influence scripts:

- `openai`
- `textrank4zh`

### Main commands

Pretrain:

```bash
python pretrain.py --dataset News
```

Fine-tune / evaluate:

```bash
python main.py --dataset News
```

Switch dataset:

```bash
python pretrain.py --dataset Weibo
python main.py --dataset Weibo
```

### Output you should expect

The training scripts print:

- initial evaluation after checkpoint loading,
- per-epoch test results,
- final reported `hit@k` and `map@k`.

They do **not** currently save a fine-tuned checkpoint in `main.py`; only `pretrain.py` saves the pretrained checkpoint.

## 15. Recommended Reading Order for the Code

If you want to understand the repository efficiently, read in this order:

1. `Make Information Diffusion Explainable.pdf`
2. `dataLoader.py`
3. `model.py`
4. `module.py`
5. `TrmBlock.py`
6. `pretrain.py`
7. `main.py`
8. `Influence_graph_infer/construct_prompt.py`
9. `Influence_graph_infer/evaluate_prompt.py`

This order mirrors the actual dependency chain:

- data,
- model,
- training,
- explainable influence derivation.

## 16. Final Takeaway

The paper's main scientific claim is:

- **explicitly inferred diffusion influence structure is more trustworthy and more useful than relying only on the raw social graph.**

The repository implements that claim in a practical way:

- infer directed influence pairs with an LLM,
- convert them into a cascade-local attention bias,
- use that bias to guide a graph-enhanced sequence predictor.

The implementation is faithful to the paper at the conceptual level, but the released code is a **clean research implementation**, not a perfectly polished artifact-level reproduction. The biggest differences are in:

- the exact attention equation,
- the fine-tuning data split,
- the state of the influence derivation scripts,
- GPU assumptions and a few incomplete optional branches.

If you extend this repository, the safest assumption is:

- the **core idea is implemented correctly**,
- but the **engineering around full reproduction still needs cleanup**.
