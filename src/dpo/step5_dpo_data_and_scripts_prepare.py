#!/usr/bin/env python3
"""
DPO data preprocessing script for eHMI fine-tuning with LlamaFactory.
Converts training database scores to DPO format with chosen/rejected pairs.
Creates training configs and scripts for DPO training.
"""

import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from sft.utils import load_instruction_prompt


def load_action_file_mapping() -> Dict[str, Dict[str, str]]:
    """Load the action file mapping configuration."""
    mapping_file = Path(__file__).parent / "action_file_mapping.json"
    try:
        with open(mapping_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise Exception(f"Error loading action file mapping: {e}")


def read_training_database(database_file: Path) -> List[Dict[str, Any]]:
    """Read training database CSV file."""
    try:
        rows = []
        with open(database_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert numeric fields
                row["id"] = int(row["id"])
                row["kernel_score"] = float(row["kernel_score"])
                rows.append(row)
        return rows
    except Exception as e:
        raise Exception(f"Error reading training database: {e}")


def load_action_data(
    experiment_log_path: Path, modality: str, mapping: Dict[str, Dict[str, str]]
) -> Dict[str, Any]:
    """Load action data from both ordinary files (mapping) and round files."""
    action_data = {}

    # Load ordinary action files from mapping
    if modality not in mapping:
        raise ValueError(f"Modality '{modality}' not found in action file mapping")

    modality_files = mapping[modality]
    for source_name, file_path in modality_files.items():
        full_path = Path(file_path)
        print(f"Trying to load {source_name} from: {full_path}")
        if full_path.exists():
            try:
                count = 0
                with open(full_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        # Store with source-specific key to avoid overwriting
                        key = f"{entry['id']}_{source_name}"
                        action_data[key] = entry
                        count += 1
                print(f"Loaded {count} entries from {source_name}: {full_path}")
            except Exception as e:
                print(f"Warning: Error reading {full_path}: {e}")
        else:
            print(f"Warning: File not found: {full_path}")

    # Load round-based action files
    round_files = list(experiment_log_path.glob("round*/actions_round*.jsonl"))
    for round_file in round_files:
        try:
            # Extract round number from path (e.g., "round1", "round2")
            round_num = Path(round_file).parent.name  # Gets "round1", "round2", etc.

            with open(round_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    # Include round info in key to prevent overwrites: "32_t1_round1"
                    action_key = f"{entry['id']}_{round_num}"
                    action_data[action_key] = entry
            print(f"Loaded round actions from: {round_file}")
        except Exception as e:
            print(f"Warning: Error reading {round_file}: {e}")

    return action_data


def extract_dpo_pairs_per_id(
    database_rows: List[Dict[str, Any]],
    min_score_gap: float = 2.0,
    top_percentage: float = 0.3,
) -> Tuple[List[Tuple], List[Tuple]]:
    """
    Extract DPO pairs: max-min pairs per ID + remaining pairs sorted by score gap.
    Returns: (max_min_pairs, remaining_pairs_sorted)
    """
    # Group by ID
    id_groups = defaultdict(list)
    for row in database_rows:
        id_groups[row["id"]].append(row)

    max_min_pairs = []
    all_remaining_pairs = []

    for id_val, rows in id_groups.items():
        if len(rows) < 2:
            continue

        # Sort by kernel_score
        rows.sort(key=lambda x: x["kernel_score"])

        # Get max-min pair
        min_row = rows[0]
        max_row = rows[-1]
        score_gap = max_row["kernel_score"] - min_row["kernel_score"]

        if score_gap >= min_score_gap:
            max_min_pairs.append((max_row, min_row, score_gap, id_val))

        # Get all other possible pairs
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                row1, row2 = rows[i], rows[j]
                gap = row2["kernel_score"] - row1["kernel_score"]

                # Skip the max-min pair we already added or gaps below threshold
                if (row1 == min_row and row2 == max_row) or gap < min_score_gap:
                    continue

                all_remaining_pairs.append((row2, row1, gap, id_val))

    # Sort remaining pairs by score gap (descending)
    all_remaining_pairs.sort(key=lambda x: x[2], reverse=True)

    # Keep top percentage of remaining pairs
    top_count = max(1, int(len(all_remaining_pairs) * top_percentage))
    remaining_pairs_sorted = all_remaining_pairs[:top_count]

    return max_min_pairs, remaining_pairs_sorted


def create_dpo_data(
    pairs: List[Tuple], action_data: Dict[str, Any], instruction: str
) -> List[Dict[str, Any]]:
    """Convert score pairs to DPO format."""
    dpo_data = []

    for chosen_row, rejected_row, _, _ in pairs:
        chosen_source = chosen_row["source_name"]
        rejected_source = rejected_row["source_name"]
        scene_id = chosen_row["id"]  # This is the scene_id

        # Determine chosen ID
        if chosen_source.startswith("round"):
            # For round sources like "round1_t2", create "{scene_id}_t{j}_{round_num}"
            # Extract round and t components: "round1_t2" -> round="round1", j="2"
            round_part, t_part = chosen_source.split("_t")
            chosen_id = f"{scene_id}_t{t_part}_{round_part}"  # "32_t2_round1"
        else:
            # For ordinary sources like "haiku1", create "{scene_id}_{source}"
            chosen_id = f"{scene_id}_{chosen_source}"

        # Determine rejected ID
        if rejected_source.startswith("round"):
            # For round sources like "round1_t2", create "{scene_id}_t{j}_{round_num}"
            # Extract round and t components: "round1_t2" -> round="round1", j="2"
            round_part, t_part = rejected_source.split("_t")
            rejected_id = f"{scene_id}_t{t_part}_{round_part}"  # "32_t2_round1"
        else:
            # For ordinary sources like "haiku1", create "{scene_id}_{source}"
            rejected_id = f"{scene_id}_{rejected_source}"

        chosen_action = action_data.get(chosen_id)
        rejected_action = action_data.get(rejected_id)

        print(
            f"ID:{scene_id}, Accept:{chosen_source}/Reject:{rejected_source} -> Looking for {chosen_id}/{rejected_id}"
        )

        # Debug: show what keys are actually available for this scene_id
        matching_keys = [k for k in action_data.keys() if str(scene_id) in str(k)]
        if len(matching_keys) <= 3:  # Only show if few matches to avoid spam
            print(f"  Available keys for scene {scene_id}: {matching_keys}")

        if not chosen_action or not rejected_action:
            print(f"Warning: Missing action data for pair {chosen_id}/{rejected_id}")
            continue

        # Create DPO entry
        dpo_entry = {
            "instruction": instruction,
            "input": chosen_action["emitter_scenario"],
            "chosen": json.dumps(
                chosen_action["actions"], ensure_ascii=False, separators=(",", ":")
            ),
            "rejected": json.dumps(
                rejected_action["actions"], ensure_ascii=False, separators=(",", ":")
            ),
        }

        dpo_data.append(dpo_entry)

    return dpo_data


def create_dataset_info(exp_name: str, output_dir: Path):
    """Create dataset_info.json file for the experiment."""
    dataset_info = {
        f"{exp_name}_train": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {
                "messages": "conversations",
                "chosen": "chosen",
                "rejected": "rejected",
            },
        },
    }

    dataset_info_path = output_dir / "dataset_info.json"
    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    print(f"Created dataset info: {dataset_info_path}")


def create_all_templates(
    exp_name: str, model_name_or_path: str, output_dir: Path, instruction: str
):
    """Create all config files and scripts from templates."""
    template_dir = Path(__file__).parent / "config_template"

    # Sanitize model name for directory
    model_name_sanitized = model_name_or_path.replace("/", "_")

    # Escape instruction for YAML
    instruction_escaped = instruction.replace('"', '\\"').replace("\n", "\\n")

    # Template variables
    template_vars = {
        "model_name_or_path": model_name_or_path,
        "dataset_dir": output_dir.as_posix(),
        "exp_name": exp_name,
        "model_name_sanitized": model_name_sanitized,
        "config_path": output_dir.as_posix(),
        "instruction": instruction_escaped,
    }

    # Get all template files from template directory
    template_files = list(template_dir.glob("*"))

    for template_path in template_files:
        if template_path.is_file():
            # Read template and substitute all variables
            with open(template_path, "r", encoding="utf-8") as f:
                template_content = f.read()

            content = template_content.format(**template_vars)

            # Determine output filename - change .txt to .yaml for config files
            if template_path.suffix == ".txt":
                output_filename = template_path.stem + ".yaml"
            else:
                output_filename = template_path.name

            output_path = output_dir / output_filename
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(content)

            # Make shell scripts executable
            if template_path.suffix == ".sh":
                output_path.chmod(0o755)

            print(f"Created: {output_path}")


def convert_to_chatml_format(dpo_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Convert DPO entry to ChatML format for DPO training."""
    conversations = [
        {"from": "system", "value": dpo_entry["instruction"]},
        {"from": "human", "value": dpo_entry["input"]},
    ]

    # DPO format needs separate chosen and rejected fields
    return {
        "conversations": conversations,
        "chosen": {"from": "gpt", "value": dpo_entry["chosen"]},
        "rejected": {"from": "gpt", "value": dpo_entry["rejected"]},
    }


def plot_score_gaps(
    max_min_pairs: List[Tuple],
    remaining_pairs: List[Tuple],
    output_dir: Path,
    top_percentage: float,
):
    """Create violin plot of score gaps for DPO pairs."""
    # Extract score gaps
    max_min_gaps = [pair[2] for pair in max_min_pairs]  # pair[2] is score_gap
    remaining_gaps = [pair[2] for pair in remaining_pairs]

    # Create dataframe for plotting
    data = []
    data.extend(
        [
            {"Score Gap": gap, "Pair Type": f"Max-Min Pairs (n={len(max_min_gaps)})"}
            for gap in max_min_gaps
        ]
    )
    data.extend(
        [
            {
                "Score Gap": gap,
                "Pair Type": f"Remaining Pairs Top {top_percentage*100:.0f}% (n={len(remaining_gaps)})",
            }
            for gap in remaining_gaps
        ]
    )

    df = pd.DataFrame(data)

    # Create violin plot
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=df, x="Pair Type", y="Score Gap", inner="box")
    plt.title("Distribution of Kernel Score Gaps in DPO Pairs")
    plt.ylabel("Kernel Score Gap")
    plt.xlabel("Pair Type")
    plt.xticks(rotation=0)  # Don't rotate labels since we have shorter names
    plt.tight_layout()

    # Save plot
    plot_path = output_dir / "score_gap_distribution.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved score gap visualization: {plot_path}")

    # Print statistics
    print(f"\nScore Gap Statistics:")
    print(
        f"Max-Min Pairs: mean={pd.Series(max_min_gaps).mean():.2f}, std={pd.Series(max_min_gaps).std():.2f}"
    )
    print(
        f"Remaining Pairs: mean={pd.Series(remaining_gaps).mean():.2f}, std={pd.Series(remaining_gaps).std():.2f}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Create DPO training data and configs from training database"
    )
    parser.add_argument(
        "--database_file",
        type=Path,
        required=True,
        help="Training database CSV file (e.g., out/temp/round1/train_database.csv)",
    )
    parser.add_argument(
        "--experiment_log_path",
        type=Path,
        required=True,
        help="Root path to experiment logs containing action files",
    )
    parser.add_argument(
        "--modality",
        type=str,
        choices=["eye", "arm", "lightbar"],
        required=True,
        help="Modality type (eye, arm, or lightbar)",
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
    parser.add_argument(
        "--min_score_gap",
        type=float,
        default=4.0,
        help="Minimum score gap required for DPO pairs (default: 2.0)",
    )
    parser.add_argument(
        "--top_percentage",
        type=float,
        default=0.3,
        help="Top percentage of remaining pairs to keep (default: 0.3 for 30%%)",
    )
    args = parser.parse_args()

    if not args.database_file.exists():
        print(f"Error: Database file not found: {args.database_file}")
        return 1
    if not args.experiment_log_path.exists():
        print(f"Error: Experiment log path not found: {args.experiment_log_path}")
        return 1
    if not args.instruction.exists():
        print(f"Error: Instruction file not found: {args.instruction}")
        return 1

    output_dir = Path(f"experiment_logs/{args.exp_name}/dpo_relates")
    train_path = output_dir / "train.json"

    try:
        # Load instruction
        instruction = load_instruction_prompt(args.instruction)

        # Load mapping and action data
        mapping = load_action_file_mapping()
        action_data = load_action_data(args.experiment_log_path, args.modality, mapping)
        print(f"Loaded {len(action_data)} action entries")

        # Read training database
        database_rows = read_training_database(args.database_file)
        print(f"Read {len(database_rows)} database entries")

        # Extract DPO pairs directly from database - no filtering needed
        max_min_pairs, remaining_pairs = extract_dpo_pairs_per_id(
            database_rows, args.min_score_gap, args.top_percentage
        )
        print(f"Using minimum score gap threshold: {args.min_score_gap}")
        print(
            f"Using top percentage for remaining pairs: {args.top_percentage} ({args.top_percentage*100:.0f}%)"
        )
        print(f"Extracted {len(max_min_pairs)} max-min pairs")
        print(
            f"Extracted {len(remaining_pairs)} top {args.top_percentage*100:.0f}% remaining pairs"
        )

        # Combine all pairs
        all_pairs = max_min_pairs + remaining_pairs

        # Create DPO data
        dpo_data = create_dpo_data(all_pairs, action_data, instruction)
        print(f"Created {len(dpo_data)} DPO training examples")

        # Convert to ChatML format for training
        train_data = [convert_to_chatml_format(entry) for entry in dpo_data]

        # Print final summary
        print(f"\nFinal Summary:")
        print(f"- Max-min pairs created: {len(max_min_pairs)}")
        print(
            f"- Other pairs (top {args.top_percentage*100:.0f}%) created: {len(remaining_pairs)}"
        )
        print(f"- Total DPO training examples: {len(dpo_data)}")

        # Write train file
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(
                train_data, f, ensure_ascii=False, separators=(",", ":"), indent=2
            )
        print(f"Wrote {len(train_data)} entries to {train_path}")

        # Create config files and scripts from templates
        create_dataset_info(args.exp_name, output_dir)
        create_all_templates(
            args.exp_name, args.model_name_or_path, output_dir, instruction
        )

        # Create score gap visualization
        plot_score_gaps(max_min_pairs, remaining_pairs, output_dir, args.top_percentage)

        print("\n📋 DPO data preparation completed successfully!")
        print(f"=📊 Train file: {train_path}")
        print(f"=📋 Dataset info: {output_dir / 'dataset_info.json'}")
        print(f"=⚙️ All template files created in: {output_dir}")

        # List all created files
        created_files = list(output_dir.glob("*"))
        for file_path in sorted(created_files):
            if file_path.is_file():
                print(f"  - {file_path.name}")
    except Exception as e:
        print(f"L Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
