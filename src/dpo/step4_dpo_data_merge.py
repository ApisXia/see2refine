#!/usr/bin/env python3
"""
DPO data merge script for creating evaluation files and score databases.
Merges pre and post evaluation results and creates score databases.
"""

import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any
import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "sft"))
from simple_assemble_kernel import kernel_function
from utils import find_best_kernel_scores
from get_entry_funcs import get_id_info_stats


def load_jsonl_file(file_path: Path) -> List[Dict[str, Any]]:
    """Load data from JSONL file."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_basename_key(video_path: str) -> str:
    """Extract basename from video path for matching pre and post evaluations."""
    return Path(video_path).stem


def extract_source_name_from_path(video_path: str) -> str:
    """
    Extract source_name from video path.
    For path like 'out/temp/round1/rendered/round1_12220_t1.mp4'
    Returns 'round1_t1'
    """
    basename = Path(video_path).stem
    parts = basename.split("_")
    if len(parts) >= 3:
        round_part = parts[0]  # round1
        test_time_part = parts[2]  # t1
        return f"{round_part}_{test_time_part}"
    else:
        return basename


def merge_evaluation_files(pre_file: Path, post_file: Path) -> List[Dict[str, Any]]:
    """
    Merge pre and post evaluation files based on video path basename.

    Args:
        pre_file: Path to pre evaluation file
        post_file: Path to post evaluation file

    Returns:
        List of merged evaluation entries in organized_evaluations.jsonl format
    """
    print(f"Loading pre-evaluation data from: {pre_file}")
    pre_data = load_jsonl_file(pre_file)

    print(f"Loading post-evaluation data from: {post_file}")
    post_data = load_jsonl_file(post_file)

    # Create dictionaries for matching by video path basename
    pre_dict = {extract_basename_key(entry["video_path"]): entry for entry in pre_data}
    post_dict = {
        extract_basename_key(entry["video_path"]): entry for entry in post_data
    }

    # Check for mismatches
    pre_keys = set(pre_dict.keys())
    post_keys = set(post_dict.keys())

    if pre_keys != post_keys:
        missing_in_post = pre_keys - post_keys
        missing_in_pre = post_keys - pre_keys

        error_msg = []
        if missing_in_post:
            error_msg.append(f"Missing in post-evaluation: {missing_in_post}")
        if missing_in_pre:
            error_msg.append(f"Missing in pre-evaluation: {missing_in_pre}")

        print(
            f"Warning: Pre and post evaluation files don't match: {'; '.join(error_msg)}"
        )

    # Use intersection of keys for iteration
    common_keys = pre_keys & post_keys
    print(f"Successfully matched {len(common_keys)} evaluation pairs")

    # Create separate entries for each source
    merged_data = []

    for basename_key in common_keys:
        pre_entry = pre_dict[basename_key]
        post_entry = post_dict[basename_key]

        video_path = pre_entry["video_path"]
        source_name = extract_source_name_from_path(video_path)

        # Extract ID from basename (assuming format: round1_12220_t1)
        parts = basename_key.split("_")
        if len(parts) >= 2:
            entry_id = int(parts[1])  # 12220 as integer
        else:
            entry_id = basename_key

        # Create separate entry for each source
        entry = {
            "id": entry_id,
            "test_times": [
                {
                    "model": source_name,
                    "pre_evaluation": {"vlm_feedback": pre_entry["vlm_feedback"]},
                    "post_evaluation": {"vlm_feedback": post_entry["vlm_feedback"]},
                }
            ],
        }

        merged_data.append(entry)

    print(f"Created {len(merged_data)} merged entries")
    return merged_data


def save_evaluation_file(data: List[Dict[str, Any]], output_path: Path):
    """Save merged evaluation data to JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Saved evaluation file to: {output_path}")


def merge_with_previous_database(
    previous_db_path: Path, new_scores: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Load previous train database and concatenate with new scores.

    Args:
        previous_db_path: Path to previous train_database.csv
        new_scores: List of new score dictionaries

    Returns:
        Combined list of all scores
    """
    print(f"Loading previous train database from: {previous_db_path}")

    # Load previous and new data as DataFrames
    previous_df = pd.read_csv(previous_db_path)
    new_df = pd.DataFrame(new_scores)

    # Concatenate
    combined_df = pd.concat([previous_df, new_df], ignore_index=True)

    print(f"Previous database: {len(previous_df)} entries")
    print(f"New data: {len(new_df)} entries")
    print(f"Combined database: {len(combined_df)} entries")

    # Convert back to list of dictionaries
    return combined_df.to_dict("records")


def extract_scores_from_evaluation(
    evaluation_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Extract all scores from evaluation data including kernel score computation.

    Args:
        evaluation_data: List of evaluation entries from organized_evaluations.jsonl

    Returns:
        List of score dictionaries with id, source_name and all scores
    """
    all_scores = []

    for entry in evaluation_data:
        entry_id = entry["id"]

        for test_time in entry["test_times"]:
            model = test_time["model"]

            # Extract all required scores without fallbacks
            targeting_score = test_time["pre_evaluation"]["vlm_feedback"][
                "message_targeting"
            ]["targeting_score"]
            user_acceptance = test_time["post_evaluation"]["vlm_feedback"][
                "user_acceptance"
            ]["score"]
            consistency_score = test_time["post_evaluation"]["vlm_feedback"][
                "consistency"
            ]["score"]
            certainty = test_time["pre_evaluation"]["vlm_feedback"][
                "intention_recognition"
            ]["certainty_score"]
            similarity = test_time["pre_evaluation"]["vlm_feedback"][
                "intention_recognition"
            ]["similarity_score"]
            trust = test_time["pre_evaluation"]["vlm_feedback"]["trust_evaluation"][
                "score"
            ]

            # Calculate kernel score
            kernel_score = kernel_function(
                targeting_score,
                user_acceptance,
                consistency_score,
                certainty,
                similarity,
                trust,
            )

            score_entry = {
                "id": entry_id,
                "source_name": model,
                "targeting_score": targeting_score,
                "user_acceptance": user_acceptance,
                "consistency_score": consistency_score,
                "certainty": certainty,
                "similarity": similarity,
                "trust": trust,
                "kernel_score": round(kernel_score, 3),
            }

            all_scores.append(score_entry)

    return all_scores


def write_csv_database(scores: List[Dict[str, Any]], output_path: Path):
    """Write scores to CSV file."""
    fieldnames = [
        "id",
        "source_name",
        "targeting_score",
        "user_acceptance",
        "consistency_score",
        "certainty",
        "similarity",
        "trust",
        "kernel_score",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scores)


def create_sampling_times_log(
    scores: List[Dict[str, Any]],
    evaluation_data: List[Dict[str, Any]],
    output_path: Path,
):
    """Create train_sampling_times_log.csv with unique IDs, initialized counters, and best kernel scores."""
    best_scores = find_best_kernel_scores(scores)

    # Compute per-ID statistics directly from scores
    id_stats = {}
    for score in scores:
        entry_id = score["id"]
        kernel_score = score["kernel_score"]

        if entry_id not in id_stats:
            id_stats[entry_id] = {"kernel_scores": [kernel_score], "model_count": 1}
        else:
            id_stats[entry_id]["kernel_scores"].append(kernel_score)
            id_stats[entry_id]["model_count"] += 1

    # Calculate worst score and gap for each ID
    for entry_id, stats in id_stats.items():
        kernel_scores = stats["kernel_scores"]
        stats["worst_kernel_score"] = min(kernel_scores)
        stats["gap_best_worst"] = max(kernel_scores) - min(kernel_scores)

    sampling_data = [
        {
            "id": entry_id,
            "expansion_times": 0,
            "dpo_selected_times": 0,
            "best_kernel_score": best_scores[entry_id]["kernel_score"],
            "best_source_name": best_scores[entry_id]["source_name"],
            "worst_score": id_stats[entry_id]["worst_kernel_score"],
            "gap": id_stats[entry_id]["gap_best_worst"],
            "model_count": id_stats[entry_id]["model_count"],
        }
        for entry_id in sorted(best_scores.keys())
    ]

    fieldnames = [
        "id",
        "expansion_times",
        "dpo_selected_times",
        "best_kernel_score",
        "best_source_name",
        "worst_score",
        "gap",
        "model_count",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampling_data)


def create_combined_evaluation_file(
    base_evaluation_file: Path, new_evaluation_file: Path, output_path: Path
):
    """
    Combine base evaluation file with newly created evaluation file.

    Args:
        base_evaluation_file: Path to existing organized_evaluations.jsonl
        new_evaluation_file: Path to newly created evaluation file
        output_path: Path to save combined evaluation file
    """
    print(f"Loading base evaluation data from: {base_evaluation_file}")
    base_data = load_jsonl_file(base_evaluation_file)

    print(f"Loading new evaluation data from: {new_evaluation_file}")
    new_data = load_jsonl_file(new_evaluation_file)

    # Combine the data
    combined_data = base_data + new_data

    print(f"Combined {len(base_data)} base entries with {len(new_data)} new entries")

    # Save combined data
    save_evaluation_file(combined_data, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Merge pre and post evaluation results and create score databases"
    )
    parser.add_argument(
        "--pre_evaluation_file",
        type=Path,
        required=True,
        help="Path to pre evaluation JSONL file",
    )
    parser.add_argument(
        "--post_evaluation_file",
        type=Path,
        required=True,
        help="Path to post evaluation JSONL file",
    )
    parser.add_argument(
        "--previous_train_database",
        type=Path,
        required=True,
        help="Path to previous train_database.csv to merge with",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=Path,
        help="Output directory for merged evaluation file and CSV databases",
    )

    args = parser.parse_args()

    # Define output paths
    merged_evaluation_file = args.output_dir / "merged_evaluation.jsonl"

    # Step 1: Merge pre and post evaluation files
    print("=== Step 1: Merging pre and post evaluation files ===")
    merged_data = merge_evaluation_files(
        args.pre_evaluation_file, args.post_evaluation_file
    )
    save_evaluation_file(merged_data, merged_evaluation_file)

    # Step 2: Create score databases
    print("=== Step 2: Creating score databases ===")

    print(f"Loading evaluation data from: {merged_evaluation_file}")
    evaluation_data = load_jsonl_file(merged_evaluation_file)

    print("Extracting scores from evaluation data...")
    new_scores = extract_scores_from_evaluation(evaluation_data)

    print(f"New scores: {len(new_scores)}")

    # Merge with previous database
    all_scores = merge_with_previous_database(args.previous_train_database, new_scores)

    # Create output paths
    train_output = args.output_dir / "train_database.csv"
    train_new_only_output = args.output_dir / "train_database_new_only.csv"
    train_sampling_log_output = args.output_dir / "train_sampling_times_log.csv"

    # Write CSV databases
    print(f"Writing combined train database to: {train_output}")
    write_csv_database(all_scores, train_output)

    print(f"Writing new data only to: {train_new_only_output}")
    write_csv_database(new_scores, train_new_only_output)

    print(f"Creating train sampling times log: {train_sampling_log_output}")
    create_sampling_times_log(all_scores, evaluation_data, train_sampling_log_output)

    print(" DPO data merge completed successfully!")


if __name__ == "__main__":
    main()
