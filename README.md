# SEE2REFINE

[![ACL 2026](https://img.shields.io/badge/ACL-2026-blue)](https://aclanthology.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2602.02063-b31b1b)](https://arxiv.org/abs/2602.02063)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-Google%20Drive-blue)](https://drive.google.com/drive/folders/12ygZZWSXsT4qhJ4xWP5LbZDDHvbgmhjW?usp=sharing)

> **SEE2REFINE** is a human-free, closed-loop framework that uses Vision-Language Models (VLMs) as automated perceptual evaluators to iteratively refine LLM-based eHMI action designers for autonomous vehicles — no human annotations required.

Paper: *SEE2REFINE: Vision-Language Feedback Improves LLM-Based eHMI Action Designers*  
Authors: Ding Xia, Xinyue Gui, Mark Colley, Zhongyi Zhou, Fan Gao, Dongyuan Li, Renhe Jiang, Takeo Igarashi

---

## Overview

The pipeline has two main phases, preceded by a dataset construction step:

```text
[Phase 0]  Scenario & Action Database Construction
              ↓
[Phase 1]  Format-aware Fine-tuning (SFT)
              ↓
[Phase 2]  Iterative Preference-based Learning (DPO × 3 rounds)
```

All three phases run independently for each of the three eHMI modalities: **eyes**, **arm**, and **lightbar**.

## Installation

**Requirements:** [Conda](https://docs.conda.io/), [Poetry](https://python-poetry.org/), Docker (for rendering)

```bash
# Create and activate the conda environment
conda create -n see2refine python=3.11 -y
conda activate see2refine

# Install Python dependencies
poetry install
```

Copy the config template and fill in your API keys:

```bash
cp config/base_config.template.yaml config/base_config.yaml
# then edit config/base_config.yaml and replace all YOUR_* placeholders
```

## Rendering Setup

Rendering uses Blender 4.5 in Docker containers with CPU or GPU support. Six images cover the three modalities × two emitter types (self-driving car, delivery robot).

See [README_docker.md](README_docker.md) for full build instructions, GPU configuration (nvidia-docker2), and parallel rendering details.

## Downloads

The following files are available on **[Google Drive](https://drive.google.com/drive/folders/12ygZZWSXsT4qhJ4xWP5LbZDDHvbgmhjW?usp=sharing)**:

| File | Description |
| --- | --- |
| `blender_assets.zip` | Blender scene files and textures required for rendering |
| `dpo_eye_round3_models.zip` | Fine-tuned DesignerLLM checkpoints for eyes modality, 7B and 1.5B (DPO Round 3) |
| `dpo_arm_round3_models.zip` | Fine-tuned DesignerLLM checkpoints for arm modality, 7B and 1.5B (DPO Round 3) |
| `dpo_lightbar_round3_models.zip` | Fine-tuned DesignerLLM checkpoints for lightbar modality, 7B and 1.5B (DPO Round 3) |

After downloading `blender_assets.zip`, unzip it into the `blender/` folder at the repository root:

```bash
unzip blender_assets.zip -d blender/
```

If you want to skip training and use the provided Round 3 checkpoints directly, unzip the model files into `ft_saves/export_models/`:

```bash
unzip dpo_eye_round3_models.zip -d ft_saves/export_models/
unzip dpo_arm_round3_models.zip -d ft_saves/export_models/
unzip dpo_lightbar_round3_models.zip -d ft_saves/export_models/
```

## Phase 0: Scenario & Action Database Construction

This phase builds the shared action database that all subsequent training phases draw from.

### Step 0.1 — Generate Traffic Scenarios

Generate diverse scenario–message pairs using a large LLM. Choose one provider:

```bash
# Using Claude
python src/scene_generation/1_basic_scene_generation_claude.py

# Using OpenAI GPT
python src/scene_generation/1_basic_scene_generation_openai.py

# Using Qwen
python src/scene_generation/1_basic_scene_generation_qwen.py
```

Scenarios are sampled from the factor space in `prompts/scene_key_factors/` (4 communication relationships × 2 emitters × 4 receivers × 8 message types × 12 directions × 3 safety levels = 6,912 combinations). Outputs to `out/synthesized_scenes/basic_scenes/`.

After generation, run selection and train/test splitting:

```bash
python src/scene_generation/2_frequency_analysis_select.py
python src/scene_generation/2_extra_train_test_split.py
```

Selected scenes are saved to `out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl`.

### Step 0.2 — Generate Initial eHMI Actions

Generate 2 action sequences per scenario per model for each modality (6 candidates per scenario total). Choose your provider:

**Eyes:**

```bash
python src/action_design/eyes/generate_eye_actions_multithread_claude.py
python src/action_design/eyes/generate_eye_actions_multithread_openai.py
python src/action_design/eyes/generate_eye_actions_multithread_qwen.py
```

**Arm:**

```bash
python src/action_design/arm/generate_arm_actions_multithread_claude.py
python src/action_design/arm/generate_arm_actions_multithread_openai.py
python src/action_design/arm/generate_arm_actions_multithread_qwen.py
```

**Lightbar:**

```bash
python src/action_design/lightbar/generate_lightbar_actions_multithread_claude.py
python src/action_design/lightbar/generate_lightbar_actions_multithread_openai.py
python src/action_design/lightbar/generate_lightbar_actions_multithread_qwen.py
```

### Step 0.3 — Render Action Videos

Render all action sequences to video via Blender inside Docker containers. See [README_docker.md](README_docker.md) for how to build the images.

```bash
# Eyes
python src/animation_gen/batch_render_with_docker_parallel_multigpu_unified.py \
  --mode eye --keyword initial \
  --data-file out/action_design/eyes/actions_initial.jsonl \
  --output-dir out/action_design/eyes/initial/rendered

# Arm
python src/animation_gen/batch_render_with_docker_parallel_multigpu_unified.py \
  --mode arm --keyword initial \
  --data-file out/action_design/arm/actions_initial.jsonl \
  --output-dir out/action_design/arm/initial/rendered

# Lightbar
python src/animation_gen/batch_render_with_docker_parallel_multigpu_unified.py \
  --mode lightbar --keyword initial \
  --data-file out/action_design/lightbar/actions_initial.jsonl \
  --output-dir out/action_design/lightbar/initial/rendered
```

Videos are rendered at 512×512 pixels at 4 FPS with 12 camera directions × 3 safety distances (36 views per action).

### Step 0.4 — VLM Evaluation

Score all rendered videos with GPT-based VLM raters in two phases (shown for `eye`; repeat for `arm` and `lightbar`):

```bash
# Post-evaluation (intended message disclosed to VLM)
python src/vlm_evaluation/VLM_video_post_evaluator_gpt.py \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl \
  --videos_folders out/action_design/eyes/initial/rendered \
  --output out/action_design/eyes/initial/gpt_evaluations_post.jsonl \
  --short eye

# Pre-evaluation (intended message withheld)
python src/vlm_evaluation/VLM_video_pre_evaluator_gpt.py \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl \
  --videos_folders out/action_design/eyes/initial/rendered \
  --output out/action_design/eyes/initial/gpt_evaluations_pre.jsonl \
  --short eye

# Score semantic similarity between VLM-interpreted and intended messages
python src/vlm_evaluation/intend_message_post_process.py \
  --evaluation_file out/action_design/eyes/initial/gpt_evaluations_pre.jsonl \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl
```

The **kernel score** K = (κ × s) + t + τ + u + c aggregates six metrics: certainty κ, similarity s, targeting t, trust τ, user acceptance u, and consistency c.

### Step 0.5 — Organize Evaluations

Merge the pre/post evaluation files into a single structured JSONL grouped by scenario ID (shown for `eye`; repeat for `arm` and `lightbar`):

```bash
python src/vlm_evaluation/organize_evaluations.py \
  --pre_evaluation_file out/action_design/eyes/initial/gpt_evaluations_pre_intended_scored.jsonl \
  --post_evaluation_file out/action_design/eyes/initial/gpt_evaluations_post.jsonl \
  --output_file out/action_design/eyes/initial/organized_evaluations.jsonl
```

## Phase 1: Format-aware Fine-tuning (SFT)

Train a **DesignerLLM-Apprentice** that reliably outputs modality-specific JSON action formats. This produces the starting checkpoint for the DPO phase.

### Step 1.0 — Build Initial Score Database

Compute kernel scores for all candidates and create the initial `train_database.csv` and `train_sampling_times_log.csv` used by both SFT and DPO Round 1:

```bash
python src/dpo/step_0_prepare_score_database.py \
  --evaluation_file out/action_design/eyes/initial/organized_evaluations.jsonl \
  --split_file out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json \
  --output_dir out/dpo/eye
```

Repeat for `arm` (`--output_dir out/dpo/arm`) and `lightbar` (`--output_dir out/dpo/lightbar`).

### Step 1.1 — Prepare SFT Data

Select the highest-scoring action per scenario from the initial database, format as ShareGPT/ChatML, and split 80/20:

```bash
# Eyes
python src/sft/simple_get_sft_data_and_scripts.py \
  --split_file out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json \
  --action_list out/action_design/eyes/initial/actions_initial.jsonl \
  --instruction prompts/eHMI_description/eyes_description-ft-sys.txt \
  --exp_name sft_eye \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct

# Arm
python src/sft/simple_get_sft_data_and_scripts.py \
  --split_file out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json \
  --action_list out/action_design/arm/initial/actions_initial.jsonl \
  --instruction prompts/eHMI_description/arm_description-ft-sys.txt \
  --exp_name sft_arm \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct

# Lightbar
python src/sft/simple_get_sft_data_and_scripts.py \
  --split_file out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json \
  --action_list out/action_design/lightbar/initial/actions_initial.jsonl \
  --instruction prompts/eHMI_description/lightbar_description-ft-sys.txt \
  --exp_name sft_lightbar \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct
```

### Step 1.2 — Run SFT with LlamaFactory

The script above writes a ready-to-run LlamaFactory config. Launch SFT for each modality:

```bash
llamafactory-cli train ft_saves/sft_eye/train_config.yaml
llamafactory-cli train ft_saves/sft_arm/train_config.yaml
llamafactory-cli train ft_saves/sft_lightbar/train_config.yaml
```

Key training hyperparameters (templates in `src/dpo/config_template/`):

| Parameter | Value |
| --- | --- |
| Base model | Qwen2.5-7B-Instruct or Qwen2.5-1.5B-Instruct |
| Fine-tuning method | LoRA (rank 8) |
| Learning rate | 5e-5 |
| Epochs | 3 |
| Precision | bfloat16 |

Export the merged checkpoint after training:

```bash
llamafactory-cli export ft_saves/sft_eye/export_config.yaml
# → ft_saves/export_base_models/eye_base_q7/
```

## Phase 2: Iterative Preference-based Learning (DPO)

Run **3 rounds** of DPO per modality. Each round: sample scenarios via importance scoring → generate diverse candidates → render → VLM-evaluate → build preference pairs → DPO fine-tune.

The full pipeline below is for the **eye** modality. To run **arm** or **lightbar**, substitute the corresponding `--parser_mode`, `--instruction_file`, `--short`, `--model_name_or_path`, and output directory (see the mapping table after Round 3).

### Round 1

**Step 1 — Generate diverse action candidates** (importance-sampled scenarios, diverse beam search):

```bash
python src/dpo/step1_generate_actions.py \
  --scenarios_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl \
  --training_log_file out/dpo/eye/train_sampling_times_log.csv \
  --instruction_file prompts/eHMI_description/eyes_description-ft-sys.txt \
  --model_name_or_path ft_saves/export_base_models/eye_base_q7/Qwen_Qwen2.5-7B-Instruct \
  --output_dir out/dpo/eye \
  --test_name round1 \
  --parser_mode eye \
  --sampling_ratio 0.20
```

**Step 2 — Render candidates:**

```bash
python src/animation_gen/batch_render_with_docker_parallel_multigpu_unified.py \
  --mode eye --keyword round1 \
  --data-file out/dpo/eye/round1/actions_round1.jsonl \
  --output-dir out/dpo/eye/round1/rendered
```

**Step 3 — VLM evaluation:**

```bash
python src/vlm_evaluation/VLM_video_post_evaluator_gpt.py \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl \
  --videos_folders out/dpo/eye/round1/rendered \
  --output out/dpo/eye/round1/gpt_evaluations_post.jsonl \
  --short eye

python src/vlm_evaluation/VLM_video_pre_evaluator_gpt.py \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl \
  --videos_folders out/dpo/eye/round1/rendered \
  --output out/dpo/eye/round1/gpt_evaluations_pre.jsonl \
  --short eye

python src/vlm_evaluation/intend_message_post_process.py \
  --evaluation_file out/dpo/eye/round1/gpt_evaluations_pre.jsonl \
  --scenario_file out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl
```

**Step 4 — Build preference pairs** (max–min pairing with gap threshold δ=4.0):

```bash
python src/dpo/step4_dpo_data_merge.py \
  --pre_evaluation_file out/dpo/eye/round1/gpt_evaluations_pre_intended_scored.jsonl \
  --post_evaluation_file out/dpo/eye/round1/gpt_evaluations_post.jsonl \
  --previous_train_database out/dpo/eye/train_database.csv \
  --output_dir out/dpo/eye/round1/
```

**Step 5 — Prepare DPO training data and config:**

```bash
python src/dpo/step5_dpo_data_and_scripts_prepare.py \
  --database_file out/dpo/eye/round1/train_database.csv \
  --modality eye \
  --instruction prompts/eHMI_description/eyes_description-ft-sys.txt \
  --experiment_log_path out/dpo/eye \
  --exp_name dpo_eye_round1 \
  --model_name_or_path ft_saves/export_base_models/eye_base_q7/Qwen_Qwen2.5-7B-Instruct
```

**Step 6 — DPO fine-tune and export:**

```bash
llamafactory-cli train ft_saves/dpo_eye_round1/train_config.yaml
llamafactory-cli export ft_saves/dpo_eye_round1/export_config.yaml
# → ft_saves/export_models/dpo_eye_round1/
```

DPO hyperparameters: β=0.2, sigmoid loss, SFT mixing weight=0.01, 1 epoch, learning rate 5e-6.

### Round 2

Repeat Steps 1–6 with:

- `--test_name round2`
- `--training_log_file out/dpo/eye/round1/train_sampling_times_log.csv` (updated log from Round 1 Step 4)
- `--model_name_or_path ft_saves/export_models/dpo_eye_round1/...` (Round 1 checkpoint)
- `--previous_train_database out/dpo/eye/round1/train_database.csv` (Round 1 database)
- `--exp_name dpo_eye_round2`

### Round 3

Repeat Steps 1–6 with:

- `--test_name round3`
- `--training_log_file out/dpo/eye/round2/train_sampling_times_log.csv` (updated log from Round 2 Step 4)
- `--model_name_or_path ft_saves/export_models/dpo_eye_round2/...` (Round 2 checkpoint)
- `--previous_train_database out/dpo/eye/round2/train_database.csv` (Round 2 database)
- `--exp_name dpo_eye_round3`

The final **DesignerLLM** is the exported Round 3 model.

### Arm and Lightbar

Run the identical 3-round procedure with these substitutions:

| Flag | Arm | Lightbar |
| --- | --- | --- |
| `--parser_mode` | `arm` | `lightbar` |
| `--instruction_file` | `prompts/eHMI_description/arm_description-ft-sys.txt` | `prompts/eHMI_description/lightbar_description-ft-sys.txt` |
| `--short` | `arm` | `lightbar` |
| `--model_name_or_path` (SFT base) | `ft_saves/export_base_models/arm_base_q7/...` | `ft_saves/export_base_models/lightbar_base_q7/...` |
| Output root | `out/dpo/arm/` | `out/dpo/lightbar/` |

## Ablation Variants

To reproduce the ablations from Table 1 in the paper, replace the generation script in Step 1 of the DPO rounds:

| Ablation | Script |
| --- | --- |
| w/o Diverse Beam Search | `src/dpo/step1_generate_actions_no_diverse_beam.py` |
| w/o Importance Sampling | `src/dpo/step1_generate_actions_no_sampling.py` |

All other steps (render, VLM evaluation, merge, prepare, fine-tune) remain identical.

## Project Structure

```text
see2refine/
├── config/
│   └── base_config.yaml               # API keys and model settings
├── prompts/
│   ├── eHMI_description/              # System prompts for eyes/arm/lightbar generation
│   ├── scene_key_factors/             # Scenario factor JSONs (6,912 combinations)
│   └── vlm_evaluate/                  # Pre/post VLM evaluation prompts
├── src/
│   ├── scene_generation/              # Traffic scenario synthesis
│   ├── action_design/                 # LLM-based eHMI action generation
│   │   ├── eyes/
│   │   ├── arm/
│   │   └── lightbar/
│   ├── animation_gen/                 # Blender rendering + Docker orchestration
│   ├── vlm_evaluation/                # VLM scoring (pre/post phases + post-processing)
│   ├── sft/                           # SFT data preparation and LlamaFactory integration
│   └── dpo/                           # DPO pipeline: sampling, merging, training prep
├── blender/                           # Blender .blend scene files and textures
├── Dockerfile.{eye,arm,lightbar}      # CPU rendering containers per modality
├── Dockerfile.{eye,arm,lightbar}.gpu  # GPU rendering containers per modality
├── docker_entrypoint.sh               # Headless Xvfb setup for Blender
└── pyproject.toml                     # Poetry dependencies
```

## Citation

```bibtex
@inproceedings{xia2026see2refine,
  title     = {SEE2REFINE: Vision-Language Feedback Improves LLM-Based eHMI Action Designers},
  author    = {Xia, Ding and Gui, Xinyue and Colley, Mark and Zhou, Zhongyi and Gao, Fan and Li, Dongyuan and Jiang, Renhe and Igarashi, Takeo},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2026}
}
```

## Acknowledgements

This work was supported by a Canon Research Fellowship and JST CRONOS (Grant Number JPMJCS24K8), Japan.
