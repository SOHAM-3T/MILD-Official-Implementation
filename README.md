# Make Information Diffusion Explainable: LLM-based Causal Framework for Diffusion Prediction

This is the clean implementation for the MILD, which has been accepted by NeurIPS 2025.

## Abstract

Information diffusion prediction, which aims to forecast future infected users during the information spreading process on social platforms, is a challenging and critical task for public opinion analysis. With the development of social platforms, mass communication has become increasingly widespread. However, most existing methods based on GNNs and sequence models mainly focus on structural and temporal patterns in social networks, suffering from spurious diffusion connections and insufficient information for the diffusion analysis. We leverage strong reasoning capabilities of LLMs and develop an LL**M**-based causal framework for d**i**ffusion inf**l**uence **d**erivation (MILD). Comprehensively integrating four key factors of social diffusion, i.e. connections, active timelines, user profiles, and comments, MILD causally infers authentic diffusion links to construct a diffusion influence graph. To validate the quality and reliability of our constructed graph, we proposed a newly designed set of evaluation metrics w.r.t. diffusion prediction. We show MILD provides a reliable information diffusion structure that 12% absolutely better than the social network structure and achieves the state-of-the-art performance on diffusion prediction. MILD is expected to contribute to high-quality, more explainable, and more trustworthy public opinion analysis.

 

![framework](./figs/framework.svg)


## Requirements

- Python 3.10+
- PyTorch 2.4.0
- PyTorch Geometric 2.6.1
- NumPy 1.26.4
- networkx 3.4.2
- scikit-learn 1.6.1


## Usage


## Datasets

- **graph.txt**: Undirected/directed social graph edges between user IDs (tab-separated).
- **cooccurance_edges.txt**: Topic/content co-occurrence edges used to augment the graph with topical proximity.
- **filtered_tweets.json**: Cleaned cascade data including `cascade` (user ID order), `timestamp`, and per-user content.
- **augmented_user_profile.json**: User profiles enriched with `# influence ability` and `# active level` buckets derived from profile signals.
- **gt.json**: Ground-truth diffusion influence pairs per cascade for evaluation.
- **prompt/our_path_w_all.json**: LLM-ready prompts per cascade that aggregate order, candidate paths, profiles, and key content.
- **cascade_biasatt.json**: Diffusion prediction data with diffusion influence edges produced by the LLM pipeline.


### Data Structure

The diffusion prediction dataset **cascade_biasatt.json** comprises the following key components:

1. **Cascade Sequences**: Temporal sequences of user IDs representing the diffusion pathway
   - Format: `[user_id_1, user_id_2, user_id_3, ...]`
   - Example: `[3836, 2069, 3899, 6, 6050, 1965, 1649, ...]`

2. **Temporal Information**: Precise timestamps for each diffusion event
   - Format: `["YYYY-MM-DD-HH:MM:SS", ...]`
   - Example: `["2011-12-19-11:08:30", "2011-12-19-11:09:05", ...]`

3. **Diffusion Analysis**:
   - `prompt`: Structured instructions for GPT-4 to infer diffusion influence
   - `bias_att`: Diffusion influence scores derived by MILD
   - `gt`: Ground truth diffusion influences extracted from comment reply pathways

## Diffusion influence graph derivation 

Code in `Influence_graph_infer/` constructs the diffusion influence graph with an LLM-driven pipeline.


- `construct_prompt.py`: Build prompts from `graph.txt`, `cooccurance_edges.txt`, `filtered_tweets.json`, and `augmented_user_profile.json`, then save to `prompt/our_path_w_all.json`.
- `evaluate_prompt.py`: Query the LLM with each prompt, collect responses, and append structured outputs for later parsing.
- `rawlist2attention.py`: Clean and merge raw LLM list outputs into de-duplicated influence edges (`bias_att`) per cascade.


1. **Construct prompts**
   - Inputs: `dataset/<DATASET>/graph.txt`, `cooccurance_edges.txt`, `filtered_tweets.json`, `augmented_user_profile.json`
   - Output: `dataset/<DATASET>/prompt/our_path_w_all.json`

2. **Evaluate the LLM with prompts**
   - Reads prompts and queries the LLM to infer likely influence pairs between users within each cascade.
   - Intermediate output: a JSON file collecting prompts and raw responses (e.g., `final_cascade_w_biasatt.json` or similar).

3. **Convert responses into the diffusion influence graph**
   - Parse and sanitize list-form responses, keeping only valid user ID pairs that appear in the cascade.
   - Output: `dataset/<DATASET>/cascade_biasatt.json` (per-cascade `bias_att` edges forming the diffusion influence graph).

This pipeline yields an LLM-derived diffusion influence structure that can be used for downstream modeling and evaluation alongside ground truth.


## Diffusion prediction

To reproduce our experimental results, follow the steps below:

**Example: News Dataset**

### Step 1: Pre-training (Required if not using provided checkpoint)

If you choose not to use our provided pre-trained checkpoint in `checkpoint/` directory, you should first pre-train the model to initialize the model weights. This step saves the model checkpoint to the `checkpoint/{dataset}.bin`, which will be used in the subsequent training process.

```bash
python pretrain.py --dataset='News'
```


### Step 2: Main Training and Evaluation

If you choose to use our provided checkpoint in the `checkpoint/` directory, you can skip Step 1. Otherwise, after completing pre-training, run the main training script:

```bash
python main.py --dataset='News'
```

### Evaluation Metrics

Our framework is evaluated:

1. **Diffusion Structure Quality**:
   - Details in Section 3.3 (E1-E4)

2. **Prediction Performance**:
   - Hit@K: Hit rate at K for future participant prediction
   - MAP@K: Mean Average Precision at K


## Model Configuration

Key hyperparameters and their descriptions:

| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| `dim` | Embedding dimension | 64 |
| `n_heads` | Number of attention heads | 6 |
| `gnn_layers` | Number of GNN Layers | 1 |
| `dropout` | Dropout rate | 0.3 |
| `max_epochs` | Maximum training epochs | 50 |




