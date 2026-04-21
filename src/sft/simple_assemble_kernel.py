#!/usr/bin/env python3
"""
Kernel functions for scoring and selecting best model entries based on evaluation metrics.
"""

import json
from typing import Dict, List, Any, Optional


def kernel_function(
    targeting_score: float,
    user_acceptance: float,
    consistency_score: float,
    certainty: float,
    similarity: float,
    trust: float,
) -> float:
    """
    Kernel function that combines evaluation scores.

    Args:
        targeting_score: Score from message_targeting (t)
        user_acceptance: Score from user_acceptance evaluation (u)
        consistency_score: Score from consistency evaluation (c)
        certainty: Certainty score from intention_recognition (κ)
        similarity: Similarity score from intention_recognition (s), multiplied with certainty
        trust: Trust score from trust_evaluation (τ)

    Returns:
        K = (κ × s) + t + τ + u + c
    """
    return (
        (certainty * similarity) + targeting_score + trust + user_acceptance + consistency_score
    )
