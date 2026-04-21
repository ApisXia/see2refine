#!/usr/bin/env python3
"""
Data preprocessing script for eHMI fine-tuning with LlamaFactory.
Converts the generated action data to ChatML format for supervised fine-tuning (SFT).
Splits output into train and valid sets (80/20 ratio).
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def load_instruction_prompt(instruction_file: Path) -> str:
    """Load the instruction prompt from file."""
    try:
        with open(instruction_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        raise FileNotFoundError(f"Instruction file not found: {instruction_file}")
    except Exception as e:
        raise Exception(f"Error reading instruction file: {e}")


def convert_to_chatml_format(
    data_entry: Dict[str, Any], instruction: str
) -> Dict[str, Any]:
    """
    Convert a single data entry to ChatML format.

    Args:
        data_entry: Dictionary containing 'generated_scenario' and 'actions'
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


def process_jsonl_file(
    input_file: Path,
    instruction: str,
    split_file: Path,
    train_file: Path,
    test_file: Path,
):
    """
    Process the JSONL input file and convert to ChatML format, then split based on predefined split.

    Args:
        input_file: Path to input JSONL file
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

    print(f"Processing input file: {input_file}")
    train_data: List[Dict[str, Any]] = []
    test_data: List[Dict[str, Any]] = []

    with open(input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entry_id = entry["id"]

                if entry_id in train_ids:
                    chatml = convert_to_chatml_format(entry, instruction)
                    train_data.append(chatml)
                elif entry_id in test_ids:
                    chatml = convert_to_chatml_format(entry, instruction)
                    test_data.append(chatml)
                else:
                    print(f"Error: ID {entry_id} not found in train or test sets")

                if line_num % 100 == 0:
                    print(f"Processed {line_num} entries...")
            except Exception as e:
                print(f"Warning: Skipping line {line_num}: {e}")

    print(f"Training samples: {len(train_data)}, Test samples: {len(test_data)}")
    print(f"Total entries: {len(train_data) + len(test_data)}")

    # Write helper
    def write_json(data: List[Dict[str, Any]], path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"), indent=2)
        print(f"Wrote {len(data)} entries to {path}")

    # Write train and test files
    write_json(train_data, train_file)
    write_json(test_data, test_file)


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
        description="Convert eHMI action data to ChatML format and split based on predefined split"
    )
    parser.add_argument(
        "--split_file",
        type=Path,
        required=True,
        help="Split file path (e.g., out/synthesized_scenes/selected_scenes/front_see_scenes_train_test_split.json)",
    )
    parser.add_argument(
        "--action_list",
        type=Path,
        required=True,
        help="Action list file path (e.g., out/sft_stage_action_designs/actions_gpt-4-1-filtered.jsonl)",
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

    if not args.split_file.exists():
        print(f"Error: Split file not found: {args.split_file}")
        return 1
    if not args.action_list.exists():
        print(f"Error: Action list file not found: {args.action_list}")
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

        process_jsonl_file(
            input_file=args.action_list,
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
