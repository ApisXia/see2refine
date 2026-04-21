#!/usr/bin/env python3
"""
Utility functions for DPO processing.
"""

from typing import List, Dict, Any


def find_best_kernel_scores(scores: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Find the entry with the largest kernel score for each unique ID.

    Args:
        scores: List of score dictionaries containing id, source_name, and kernel_score

    Returns:
        Dictionary mapping id to the best scoring entry for that id
    """
    best_scores = {}

    for score in scores:
        entry_id = score["id"]
        kernel_score = score["kernel_score"]

        if (
            entry_id not in best_scores
            or kernel_score > best_scores[entry_id]["kernel_score"]
        ):
            best_scores[entry_id] = score

    return best_scores
