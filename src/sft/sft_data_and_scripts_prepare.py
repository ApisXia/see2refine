#!/usr/bin/env python3
"""
Data preprocessing script for eHMI fine-tuning with LlamaFactory.
Uses kernel function to select best scoring entries from evaluation data.
Converts the selected action data to ChatML format for supervised fine-tuning (SFT).
Splits output into train and valid sets (80/20 ratio).
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

from get_entry_funcs import find_highest_scoring_entries
from utils import (
    load_jsonl_file,
    load_actions_by_id,
    load_instruction_prompt,
    write_json_file,
)

# action_file_mapping_dict = {
#     "openai1": "out/sft_stage_action_designs/eyes/actions_gpt-4-1-filtered.jsonl",
#     "openai2": "out/sft_stage_action_designs/eyes/actions_gpt-4-1_2-filtered.jsonl",
#     "haiku1": "out/sft_stage_action_designs/eyes/actions_claude_3_5_haiku_latest-filtered.jsonl",
#     "haiku2": "out/sft_stage_action_designs/eyes/actions_claude_3_5_haiku_latest_2-filtered-unique.jsonl",
#     "qwen1": "out/sft_stage_action_designs/eyes/actions_Qwen_Qwen3-235B-A22B-Instruct-2507-filtered.jsonl",
#     "qwen2": "out/sft_stage_action_designs/eyes/actions_Qwen_Qwen3-235B-A22B-Instruct-2507_2-filtered.jsonl",
# }

# action_file_mapping_dict = {
#     "openai1": "out/sft_stage_action_designs/arm/actions_gpt-4-1.jsonl",
#     "openai2": "out/sft_stage_action_designs/arm/actions_gpt-4-1_2.jsonl",
#     "haiku1": "out/sft_stage_action_designs/arm/actions_claude_3_5_haiku_latest.jsonl",
#     "haiku2": "out/sft_stage_action_designs/arm/actions_claude_3_5_haiku_latest_2.jsonl",
#     "qwen1": "out/sft_stage_action_designs/arm/actions_Qwen_Qwen3-235B-A22B-Instruct-2507.jsonl",
#     "qwen2": "out/sft_stage_action_designs/arm/actions_Qwen_Qwen3-235B-A22B-Instruct-2507_2.jsonl",
# }

action_file_mapping_dict = {
    "openai1": "out/sft_stage_action_designs/lightbar/actions_gpt-4-1_1.jsonl",
    "openai2": "out/sft_stage_action_designs/lightbar/actions_gpt-4-1_2.jsonl",
    "openai3": "out/sft_stage_action_designs/lightbar/actions_gpt-4-1_3.jsonl",
    "openai4": "out/sft_stage_action_designs/lightbar/actions_gpt-4-1_4.jsonl",
    "haiku1": "out/sft_stage_action_designs/lightbar/actions_claude_3_5_haiku_latest_1.jsonl",
    "haiku2": "out/sft_stage_action_designs/lightbar/actions_claude_3_5_haiku_latest_2.jsonl",
}


def load_evaluation_data(evaluation_file: Path) -> List[Dict[str, Any]]:
    """Load evaluation data from JSONL file."""
    return load_jsonl_file(evaluation_file)


def convert_to_chatml_format(
    data_entry: Dict[str, Any], instruction: str
) -> Dict[str, Any]:
    """
    Convert a single data entry to ChatML format.

    Args:
        data_entry: Dictionary containing 'emitter_scenario' and 'actions'
        instruction: The system instruction for the task

    Returns:
        Dictionary in ChatML format with 'messages' containing system, user, and assistant messages
    """
    scenario = data_entry["emitter_scenario"].strip()
    actions = data_entry["actions"]

    # Serialize actions into a compact JSON string for SFT
    output_str = json.dumps(actions, ensure_ascii=False, separators=(",", ":"))

    # Create ShareGPT format with messages (using "from" and "value" fields)
    messages = [
        {"from": "system", "value": instruction},
        {"from": "human", "value": scenario},
        {"from": "gpt", "value": output_str},
    ]

    return {"conversations": messages}


def process_selected_entries(
    best_scoring_entries: Dict[str, Dict[str, Any]],
    instruction: str,
    split_file: Path,
    train_file: Path,
    test_file: Path,
):
    """
    Process the selected best scoring entries and convert to ChatML format, then split based on predefined split.

    Args:
        best_scoring_entries: Dictionary of model -> best entry data
        instruction: The instruction text
        split_file: Path to JSON file containing train_ids and test_ids
        train_file: Path to output train JSON file
        test_file: Path to output test JSON file
    """

    print(f"Loading split from: {split_file}")
    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    train_ids = set(split_data["train_ids"])
    test_ids = set(split_data["test_ids"])

    # Pre-load all action files to avoid repeated file I/O
    print("Pre-loading action files...")
    action_data_cache = {}
    for model, file_path in action_file_mapping_dict.items():
        action_file_path = Path(file_path)
        if action_file_path.exists():
            action_data_cache[model] = load_actions_by_id(action_file_path)
            print(f"Loaded {len(action_data_cache[model])} actions for model {model}")
        else:
            print(f"Warning: Action file not found: {action_file_path}")

    print("Processing selected entries...")
    train_data: List[Dict[str, Any]] = []
    test_data: List[Dict[str, Any]] = []

    for entry_id, entry_data in best_scoring_entries.items():
        model = entry_data["model"]
        kernel_score = entry_data["kernel_score"]

        print(
            f"Entry ID {entry_id}: Best Model {model}, Kernel Score: {kernel_score:.3f}"
        )

        # Find corresponding action data from cache
        if model not in action_data_cache:
            print(f"Warning: No cached action data for model {model}")
            continue

        actions_by_id = action_data_cache[model]

        if entry_id not in actions_by_id:
            print(
                f"Warning: Entry ID {entry_id} not found in action file for model {model}"
            )
            continue

        action_entry = actions_by_id[entry_id]

        # Convert to ChatML format
        chatml = convert_to_chatml_format(action_entry, instruction)

        # Add to train or test set based on split
        if entry_id in train_ids:
            train_data.append(chatml)
        elif entry_id in test_ids:
            test_data.append(chatml)
        else:
            print(f"Error: ID {entry_id} not found in train or test sets")

    print(f"Training samples: {len(train_data)}, Test samples: {len(test_data)}")
    print(f"Total entries: {len(train_data) + len(test_data)}")

    # Write train and test files
    write_json_file(train_data, train_file)
    write_json_file(test_data, test_file)


def create_dataset_info(exp_name: str, output_dir: Path):
    """Create dataset_info.json file for the experiment."""
    dataset_info = {
        f"{exp_name}_train": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
        },
        f"{exp_name}_test": {
            "file_name": "test.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
        },
    }

    dataset_info_path = output_dir / "dataset_info.json"
    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    print(f"Created dataset info: {dataset_info_path}")


def create_sft_config(
    exp_name: str, model_name_or_path: str, output_dir: Path, instruction: str
):
    """Create sft_train.yaml config file for the experiment."""
    # Load template
    template_path = Path(__file__).parent / "config_template" / "sft_train.txt"
    with open(template_path, "r", encoding="utf-8") as f:
        template_content = f.read()

    # Sanitize model name for directory
    model_name_sanitized = model_name_or_path.replace("/", "_")

    # Fill template
    config_content = template_content.format(
        model_name_or_path=model_name_or_path,
        dataset_dir=output_dir.as_posix(),
        exp_name=exp_name,
        model_name_sanitized=model_name_sanitized,
    )

    config_path = output_dir / "sft_train.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"Created SFT config: {config_path}")


def create_merge_config(exp_name: str, model_name_or_path: str, output_dir: Path):
    """Create sft_merge.yaml config file for the experiment."""
    # Load template
    template_path = Path(__file__).parent / "config_template" / "sft_merge.txt"
    with open(template_path, "r", encoding="utf-8") as f:
        template_content = f.read()

    # Sanitize model name for directory
    model_name_sanitized = model_name_or_path.replace("/", "_")

    # Fill template
    config_content = template_content.format(
        model_name_or_path=model_name_or_path,
        exp_name=exp_name,
        model_name_sanitized=model_name_sanitized,
    )

    config_path = output_dir / "sft_merge.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"Created merge config: {config_path}")


def create_inference_config(
    exp_name: str, model_name_or_path: str, output_dir: Path, instruction: str
):
    """Create chat_sft_after_merge.yaml config file for the experiment."""
    # Load template
    template_path = (
        Path(__file__).parent / "config_template" / "chat_sft_after_merge.txt"
    )
    with open(template_path, "r", encoding="utf-8") as f:
        template_content = f.read()

    # Sanitize model name for directory
    model_name_sanitized = model_name_or_path.replace("/", "_")

    # Escape instruction for YAML
    instruction_escaped = instruction.replace('"', '\\"').replace("\n", "\\n")

    # Fill template
    config_content = template_content.format(
        exp_name=exp_name,
        model_name_sanitized=model_name_sanitized,
        instruction=instruction_escaped,
    )

    config_path = output_dir / "chat_sft_after_merge.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"Created inference config: {config_path}")


def create_shell_scripts(output_dir: Path):
    """Create shell script files for the experiment."""
    script_templates = [
        (
            "run_sft_train.sh",
            "#!/bin/bash\nllamafactory-cli train {config_path}/sft_train.yaml\n",
        ),
        (
            "run_sft_merge.sh",
            "#!/bin/bash\nllamafactory-cli export {config_path}/sft_merge.yaml\n",
        ),
        (
            "chat_sft_after_merge.sh",
            "#!/bin/bash\nllamafactory-cli chat {config_path}/chat_sft_after_merge.yaml\n",
        ),
    ]

    for script_name, template in script_templates:
        script_content = template.format(config_path=output_dir.as_posix())
        script_path = output_dir / script_name

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)

        # Make script executable
        script_path.chmod(0o755)
        print(f"Created script: {script_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert eHMI action data to ChatML format using kernel-scored best entries and split based on predefined split"
    )
    parser.add_argument(
        "--evaluation_file",
        type=Path,
        required=True,
        help="Path to organized_evaluations.jsonl file",
    )
    parser.add_argument(
        "--split_file",
        type=Path,
        required=True,
        help="Split file path (e.g., out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json)",
    )
    parser.add_argument(
        "--instruction",
        type=Path,
        required=True,
        help="System instruction file path",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        required=True,
        help="Experiment name for output directory",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Model name or path for fine-tuning",
    )
    args = parser.parse_args()

    if not args.evaluation_file.exists():
        print(f"Error: Evaluation file not found: {args.evaluation_file}")
        return 1
    if not args.split_file.exists():
        print(f"Error: Split file not found: {args.split_file}")
        return 1
    if not args.instruction.exists():
        print(f"Error: Instruction file not found: {args.instruction}")
        return 1

    output_dir = Path(f"experiment_logs/{args.exp_name}/sft_relates")
    train_path = output_dir / "train.json"
    test_path = output_dir / "test.json"

    try:
        # Load instruction for config generation
        instruction = load_instruction_prompt(args.instruction)

        # Load evaluation data
        print(f"Loading evaluation data from: {args.evaluation_file}")
        evaluation_data = load_evaluation_data(args.evaluation_file)

        # Find best scoring entries for each model
        print("Finding highest scoring entries for each model...")
        best_scoring_entries = find_highest_scoring_entries(evaluation_data)

        print(f"Found {len(best_scoring_entries)} models with best entries")

        # Process selected entries and create train/test split
        process_selected_entries(
            best_scoring_entries=best_scoring_entries,
            instruction=instruction,
            split_file=args.split_file,
            train_file=train_path,
            test_file=test_path,
        )

        # Create dataset_info.json, config files, and shell scripts
        create_dataset_info(args.exp_name, output_dir)
        create_sft_config(
            args.exp_name, args.model_name_or_path, output_dir, instruction
        )
        create_merge_config(args.exp_name, args.model_name_or_path, output_dir)
        create_inference_config(
            args.exp_name, args.model_name_or_path, output_dir, instruction
        )
        create_shell_scripts(output_dir)

        print("\n✅ Preprocessing and split completed successfully!")
        print(f"📁 Train file: {train_path}")
        print(f"📁 Test file: {test_path}")
        print(f"📁 Dataset info: {output_dir / 'dataset_info.json'}")
        print(f"📁 SFT config: {output_dir / 'sft_train.yaml'}")
        print(f"📁 Merge config: {output_dir / 'sft_merge.yaml'}")
        print(f"📁 Inference config: {output_dir / 'chat_sft_after_merge.yaml'}")
        print(
            f"🔧 Shell scripts: {output_dir}/run_sft_train.sh, run_sft_merge.sh, chat_sft_after_merge.sh"
        )
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
