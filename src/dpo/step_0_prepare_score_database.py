#!/usr/bin/env python3
"""
Score database preparation script for DPO training.
Extracts all scores from evaluation data and creates train/test CSV databases.
"""

import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any
import sys
import os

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


def load_split_data(split_file: Path) -> tuple[set[str], set[str]]:
    """Load train/test split data."""
    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    return set(split_data["train_ids"]), set(split_data["test_ids"])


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

    # Get per-ID statistics from the evaluation data
    id_stats = get_id_info_stats(evaluation_data)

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


def main():
    parser = argparse.ArgumentParser(
        description="Prepare score database for DPO training"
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
        help="Path to train/test split JSON file",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory path for train_database.csv and test_database.csv",
    )

    args = parser.parse_args()

    train_output = args.output_dir / "train_database.csv"
    test_output = args.output_dir / "test_database.csv"
    train_sampling_log_output = args.output_dir / "train_sampling_times_log.csv"

    print(f"Loading evaluation data from: {args.evaluation_file}")
    evaluation_data = load_jsonl_file(args.evaluation_file)

    print(f"Loading split data from: {args.split_file}")
    train_ids, test_ids = load_split_data(args.split_file)

    print("Extracting scores from evaluation data...")
    all_scores = extract_scores_from_evaluation(evaluation_data)

    # Split scores based on train/test IDs
    train_scores = [score for score in all_scores if score["id"] in train_ids]
    test_scores = [score for score in all_scores if score["id"] in test_ids]

    print(f"Train scores: {len(train_scores)}, Test scores: {len(test_scores)}")

    # Write CSV databases
    print(f"Writing train database to: {train_output}")
    write_csv_database(train_scores, train_output)

    print(f"Writing test database to: {test_output}")
    write_csv_database(test_scores, test_output)

    print(f"Creating train sampling times log: {train_sampling_log_output}")
    create_sampling_times_log(train_scores, evaluation_data, train_sampling_log_output)

    print("✅ Score database preparation completed successfully!")


if __name__ == "__main__":
    main()
