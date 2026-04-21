#!/usr/bin/env python3
"""
Plot distribution of all scores from organized evaluation data using violin plots
"""

import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from sft.simple_assemble_kernel import kernel_function


def load_organized_data(file_path: str) -> List[Dict[str, Any]]:
    """Load organized evaluation data from JSONL file"""
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def extract_all_scores(data: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Extract all scores from the organized data"""
    scores = {
        "certainty_score": [],
        "similarity_score": [],
        "targeting_score": [],
        "trust_evaluation_score": [],
        "user_acceptance_score": [],
        "consistency_score": [],
        "certainty_similarity_product": [],
    }

    for item in data:
        for test_time in item["test_times"]:
            # Pre-evaluation scores
            if "pre_evaluation" in test_time:
                pre_eval = test_time["pre_evaluation"]["vlm_feedback"]

                # Intention recognition scores
                if "intention_recognition" in pre_eval:
                    intention = pre_eval["intention_recognition"]
                    if "certainty_score" in intention:
                        certainty = intention["certainty_score"]
                        scores["certainty_score"].append(certainty)

                        if "similarity_score" in intention:
                            similarity = intention["similarity_score"]
                            scores["similarity_score"].append(similarity)

                            # Calculate product
                            product = certainty * similarity
                            scores["certainty_similarity_product"].append(product)

                # Message targeting score
                if "message_targeting" in pre_eval:
                    targeting = pre_eval["message_targeting"]
                    if "targeting_score" in targeting:
                        scores["targeting_score"].append(targeting["targeting_score"])

                # Trust evaluation score
                if "trust_evaluation" in pre_eval:
                    trust = pre_eval["trust_evaluation"]
                    if "score" in trust:
                        scores["trust_evaluation_score"].append(trust["score"])

            # Post-evaluation scores
            if "post_evaluation" in test_time:
                post_eval = test_time["post_evaluation"]["vlm_feedback"]

                # User acceptance score
                if "user_acceptance" in post_eval:
                    acceptance = post_eval["user_acceptance"]
                    if "score" in acceptance:
                        scores["user_acceptance_score"].append(acceptance["score"])

                # Consistency score
                if "consistency" in post_eval:
                    consistency = post_eval["consistency"]
                    if "score" in consistency:
                        scores["consistency_score"].append(consistency["score"])

    return scores


def calculate_kernel_scores(data: List[Dict[str, Any]]) -> List[float]:
    """Calculate kernel scores for all valid entries using the kernel function"""
    kernel_scores = []
    
    for item in data:
        for test_time in item["test_times"]:
            # Extract required scores
            targeting_score = None
            user_acceptance = None
            consistency_score = None
            certainty = None
            similarity = None
            trust = None

            # Pre-evaluation scores
            if "pre_evaluation" in test_time:
                pre_eval = test_time["pre_evaluation"]["vlm_feedback"]

                # Get intention recognition scores
                if "intention_recognition" in pre_eval:
                    intention = pre_eval["intention_recognition"]
                    certainty = intention.get("certainty_score")
                    similarity = intention.get("similarity_score")

                # Get targeting score
                if "message_targeting" in pre_eval:
                    targeting = pre_eval["message_targeting"]
                    targeting_score = targeting.get("targeting_score")

                # Get trust score
                if "trust_evaluation" in pre_eval:
                    trust = pre_eval["trust_evaluation"].get("score")

            # Post-evaluation scores
            if "post_evaluation" in test_time:
                post_eval = test_time["post_evaluation"]["vlm_feedback"]

                # Get user acceptance score
                if "user_acceptance" in post_eval:
                    acceptance = post_eval["user_acceptance"]
                    user_acceptance = acceptance.get("score")

                # Get consistency score
                if "consistency" in post_eval:
                    consistency = post_eval["consistency"]
                    consistency_score = consistency.get("score")

            # Calculate kernel score if all required scores are available
            if all(score is not None for score in [targeting_score, user_acceptance, consistency_score, certainty, similarity, trust]):
                kernel_score = kernel_function(
                    targeting_score=targeting_score,
                    user_acceptance=user_acceptance,
                    consistency_score=consistency_score,
                    certainty=certainty,
                    similarity=similarity,
                    trust=trust,
                )
                kernel_scores.append(kernel_score)
    
    return kernel_scores




def plot_combined_analysis(scores: Dict[str, List[float]], kernel_scores: List[float], output_path: str = None):
    """Plot combined analysis with score distributions and kernel analysis in 2-row layout"""
    # Filter out empty score lists
    valid_scores = {name: values for name, values in scores.items() if values}
    
    # Create figure with 2 rows
    fig, axes = plt.subplots(2, 7, figsize=(28, 12))
    fig.suptitle("VLM Evaluation Scores and Kernel Function Analysis", fontsize=18, fontweight="bold")
    
    # Score names and their display labels
    score_info = {
        "certainty_score": "Certainty Score\n(Intention Recognition)",
        "similarity_score": "Similarity Score\n(Intention Recognition)",
        "targeting_score": "Targeting Score\n(Message Targeting)",
        "trust_evaluation_score": "Trust Evaluation Score",
        "user_acceptance_score": "User Acceptance Score",
        "consistency_score": "Consistency Score",
        "certainty_similarity_product": "Certainty × Similarity\nProduct",
    }
    
    # TOP ROW: Original score distributions
    plot_idx = 0
    for score_name, display_name in score_info.items():
        if score_name in valid_scores:
            ax = axes[0, plot_idx]
            values = valid_scores[score_name]

            # Create violin plot
            vp = ax.violinplot(values, positions=[1], showmeans=True, showmedians=True)
            vp["bodies"][0].set_facecolor("lightblue")
            vp["bodies"][0].set_alpha(0.7)

            # Add statistics text
            mean_val = np.mean(values)
            median_val = np.median(values)
            std_val = np.std(values)
            n_val = len(values)

            stats_text = f"n = {n_val}\nMean = {mean_val:.2f}\nMedian = {median_val:.2f}\nStd = {std_val:.2f}"
            ax.text(
                1.15,
                0.5,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="center",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

            ax.set_title(display_name, fontweight="bold", fontsize=10)
            ax.set_ylabel("Score Value")
            ax.grid(True, alpha=0.3)

            # Set y-axis limits based on expected score ranges
            if "similarity" in score_name and "product" not in score_name:
                ax.set_ylim(-0.05, 1.05)  # Original similarity score [0,1]
            elif "product" in score_name:
                ax.set_ylim(0, max(values) * 1.1)  # Product can be larger
            else:
                ax.set_ylim(0.5, 10.5)  # Most scores are 1-10

            plot_idx += 1

    # Hide unused subplots in top row
    for i in range(plot_idx, 7):
        axes[0, i].set_visible(False)
    
    # BOTTOM ROW: Kernel function analysis (simplified)
    # Final kernel scores distribution
    ax = axes[1, 0]
    if kernel_scores:
        vp = ax.violinplot(kernel_scores, positions=[1], showmeans=True, showmedians=True)
        vp["bodies"][0].set_facecolor("darkgreen")
        vp["bodies"][0].set_alpha(0.7)
        
        mean_kernel = np.mean(kernel_scores)
        std_kernel = np.std(kernel_scores)
        ax.text(1.15, 0.5, f"n={len(kernel_scores)}\nμ={mean_kernel:.2f}\nσ={std_kernel:.2f}", 
               transform=ax.transAxes, verticalalignment="center", fontsize=8,
               bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        
        ax.set_title("Kernel Scores\n(Combined Value)", fontweight="bold", fontsize=10)
        ax.set_ylabel("Kernel Score")
        ax.grid(True, alpha=0.3)
    
    # Kernel function formula and explanation
    ax = axes[1, 1]
    ax.text(0.5, 0.8, "Kernel Function:", ha="center", fontsize=12, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.6, "K = targeting + acceptance +\nconsistency + (certainty × similarity)", 
           ha="center", fontsize=10, transform=ax.transAxes,
           bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.text(0.5, 0.3, f"Total kernel samples: {len(kernel_scores)}\nOne combined value per sample", 
           ha="center", fontsize=9, transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    
    # Hide unused subplots in bottom row
    for i in range(2, 7):
        axes[1, i].set_visible(False)
    
    plt.tight_layout()
    
    # Save or show plot
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Combined analysis plot saved to: {output_path}")
    else:
        plt.show()

    # Print summary statistics
    print("\n=== SCORE DISTRIBUTION SUMMARY ===")
    for score_name, values in valid_scores.items():
        if values:
            print(f"\n{score_info[score_name]}:")
            print(f"  Count: {len(values)}")
            print(f"  Mean: {np.mean(values):.2f}")
            print(f"  Median: {np.median(values):.2f}")
            print(f"  Std: {np.std(values):.2f}")
            print(f"  Min: {np.min(values):.2f}")
            print(f"  Max: {np.max(values):.2f}")
            print(f"  Range: {np.min(values):.2f} - {np.max(values):.2f}")
    
    if kernel_scores:
        print(f"\nKernel Scores:")
        print(f"  Count: {len(kernel_scores)}")
        print(f"  Mean: {np.mean(kernel_scores):.2f}")
        print(f"  Median: {np.median(kernel_scores):.2f}")
        print(f"  Std: {np.std(kernel_scores):.2f}")
        print(f"  Min: {np.min(kernel_scores):.2f}")
        print(f"  Max: {np.max(kernel_scores):.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot distribution of VLM evaluation scores"
    )
    parser.add_argument("input_file", help="Path to organized evaluations JSONL file")
    parser.add_argument("--output", "-o", help="Output path for plot (optional)")

    args = parser.parse_args()

    # Validate input file
    if not Path(args.input_file).exists():
        print(f"Error: Input file '{args.input_file}' does not exist")
        return

    print(f"Loading data from: {args.input_file}")
    data = load_organized_data(args.input_file)
    print(f"Loaded {len(data)} evaluation items")

    print("Extracting scores...")
    scores = extract_all_scores(data)
    
    print("Calculating kernel scores...")
    kernel_scores = calculate_kernel_scores(data)
    print(f"Calculated {len(kernel_scores)} kernel scores")

    # Set default output path if not provided
    output_path = args.output
    if not output_path:
        input_path = Path(args.input_file)
        output_path = input_path.parent / f"{input_path.stem}_score_distributions.png"

    print("Creating combined analysis plot...")
    plot_combined_analysis(scores, kernel_scores, output_path)


if __name__ == "__main__":
    main()
