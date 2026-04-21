#!/usr/bin/env python3
"""
Functions for selecting and retrieving entries based on evaluation criteria.
"""

import json
from typing import Dict, List, Any, Optional
from simple_assemble_kernel import kernel_function


def find_highest_scoring_entries(
    evaluation_data: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Find the best model's result for each entry ID based on kernel score.

    Args:
        evaluation_data: List of evaluation entries from organized_evaluations.jsonl

    Returns:
        Dictionary mapping entry IDs to their best scoring model results with computed scores

    Raises:
        ValueError: If required score fields are missing from evaluation data
    """
    id_best_scores = {}

    for entry in evaluation_data:
        entry_id = entry["id"]

        for test_time in entry["test_times"]:
            model = test_time["model"]

            try:
                # Extract required scores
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
                trust = test_time["pre_evaluation"]["vlm_feedback"][
                    "trust_evaluation"
                ]["score"]

            except KeyError as e:
                print(
                    f"Error: Missing required score field {e} for model {model} in entry {entry_id}"
                )
                continue

            # Calculate kernel score
            kernel_score = kernel_function(
                targeting_score,
                user_acceptance,
                consistency_score,
                certainty,
                similarity,
                trust,
            )

            # Track best score for this entry ID
            if (
                entry_id not in id_best_scores
                or kernel_score > id_best_scores[entry_id]["kernel_score"]
            ):
                id_best_scores[entry_id] = {
                    "entry_id": entry_id,
                    "model": model,
                    "kernel_score": kernel_score,
                    "targeting_score": targeting_score,
                    "user_acceptance": user_acceptance,
                    "consistency_score": consistency_score,
                    "certainty": certainty,
                    "similarity": similarity,
                    "trust": trust,
                    "test_time_data": test_time,
                }

    return id_best_scores


def get_id_info_stats(
    evaluation_data: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Calculate statistics for each ID including best, worst, gap, and count of models per ID.
    Similar to find_highest_scoring_entries, processes evaluation data directly.

    Args:
        evaluation_data: List of evaluation entries from organized_evaluations.jsonl

    Returns:
        Dictionary mapping entry_id to statistics (best_score, worst_score, gap, model_count)
    """
    id_stats = {}

    for entry in evaluation_data:
        entry_id = entry["id"]

        # Track all scores for this ID
        if entry_id not in id_stats:
            id_stats[entry_id] = {"kernel_scores": []}

        for test_time in entry["test_times"]:
            model = test_time["model"]

            try:
                # Extract required scores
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
                trust = test_time["pre_evaluation"]["vlm_feedback"][
                    "trust_evaluation"
                ]["score"]

            except KeyError as e:
                print(
                    f"Error: Missing required score field {e} for model {model} in entry {entry_id}"
                )
                continue

            # Calculate kernel score
            kernel_score = kernel_function(
                targeting_score,
                user_acceptance,
                consistency_score,
                certainty,
                similarity,
                trust,
            )

            # Add to this ID's scores
            id_stats[entry_id]["kernel_scores"].append(kernel_score)

    # Calculate statistics for each ID
    for entry_id, data in id_stats.items():
        scores = data["kernel_scores"]
        if scores:
            best_score = max(scores)
            worst_score = min(scores)
            gap = best_score - worst_score
            count = len(scores)

            id_stats[entry_id] = {
                "best_kernel_score": best_score,
                "worst_kernel_score": worst_score,
                "gap_best_worst": round(gap, 3),
                "model_count": count,
            }
        else:
            raise ValueError(f"No valid scores found for entry ID {entry_id}")

    return id_stats
