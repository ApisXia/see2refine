#!/usr/bin/env python3
"""
Organize VLM evaluation data by ID and model type
Each ID should have 6 test times (different models), each with pre and post evaluation data
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any


def extract_id_and_model(video_path: str) -> tuple:
    """Extract ID and model from video path like 'batch_render_docker/qwen2_10006.mp4'"""
    filename = Path(video_path).name
    name_without_ext = filename.replace(".mp4", "")
    parts = name_without_ext.split("_")

    if len(parts) >= 2:
        model = parts[0]
        try:
            video_id = int(parts[1])
            return video_id, model
        except ValueError:
            return None, None
    return None, None


def load_evaluation_file(file_path: str) -> List[Dict[str, Any]]:
    """Load evaluation data from JSONL file"""
    evaluations = []
    with open(file_path, "r") as f:
        for line_num, line in enumerate(f, 1):
            try:
                evaluation = json.loads(line.strip())
                evaluations.append(evaluation)
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num} in {file_path}: {e}")
                continue
    return evaluations


def organize_evaluations(pre_file: str, post_file: str) -> Dict[int, Dict[str, Any]]:
    """Organize evaluations by ID and model"""
    print("Loading pre-evaluation data...")
    pre_evaluations = load_evaluation_file(pre_file)
    print(f"Loaded {len(pre_evaluations)} pre-evaluations")

    print("Loading post-evaluation data...")
    post_evaluations = load_evaluation_file(post_file)
    print(f"Loaded {len(post_evaluations)} post-evaluations")

    # Group by ID and model
    organized = defaultdict(lambda: defaultdict(dict))

    # Process pre-evaluations
    print("Processing pre-evaluations...")
    for eval_data in pre_evaluations:
        video_id, model = extract_id_and_model(eval_data["video_path"])
        if video_id is not None and model is not None:
            organized[video_id][model]["pre_evaluation"] = eval_data

    # Process post-evaluations
    print("Processing post-evaluations...")
    for eval_data in post_evaluations:
        video_id, model = extract_id_and_model(eval_data["video_path"])
        if video_id is not None and model is not None:
            organized[video_id][model]["post_evaluation"] = eval_data

    return organized


def create_final_structure(
    organized_data: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert organized data to final structure"""
    final_data = []

    incomplete_ids = []
    missing_data_summary = defaultdict(lambda: defaultdict(list))

    for video_id in sorted(organized_data.keys()):
        models_data = organized_data[video_id]

        # Check if this ID has 6 test times (models)
        num_models = len(models_data)
        if num_models != 6:
            incomplete_ids.append(
                {
                    "id": video_id,
                    "num_models": num_models,
                    "available_models": list(models_data.keys()),
                }
            )

        # Create test_times array from all available models
        test_times = []
        for model in sorted(models_data.keys()):
            test_time = {"model": model}

            # Check for missing pre/post data
            if "pre_evaluation" not in models_data[model]:
                missing_data_summary[video_id]["missing_pre"].append(model)
            else:
                test_time["pre_evaluation"] = models_data[model]["pre_evaluation"]

            if "post_evaluation" not in models_data[model]:
                missing_data_summary[video_id]["missing_post"].append(model)
            else:
                test_time["post_evaluation"] = models_data[model]["post_evaluation"]

            test_times.append(test_time)

        final_data.append({"id": video_id, "test_times": test_times})

    return final_data, incomplete_ids, dict(missing_data_summary)


def main():
    parser = argparse.ArgumentParser(
        description="Organize VLM pre/post evaluation files into a structured JSONL grouped by scenario ID"
    )
    parser.add_argument(
        "--pre_evaluation_file",
        type=str,
        required=True,
        help="Path to pre-evaluation JSONL with intended scores (gpt_evaluations_pre_intended_scored.jsonl)",
    )
    parser.add_argument(
        "--post_evaluation_file",
        type=str,
        required=True,
        help="Path to post-evaluation JSONL (gpt_evaluations_post.jsonl)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output path for organized_evaluations.jsonl",
    )
    args = parser.parse_args()

    pre_file = args.pre_evaluation_file
    post_file = args.post_evaluation_file
    output_file = args.output_file

    # Organize the data
    organized_data = organize_evaluations(pre_file, post_file)

    print(f"\nFound {len(organized_data)} unique IDs")

    # Create final structure
    print("Creating final structure...")
    final_data, incomplete_ids, missing_data_summary = create_final_structure(
        organized_data
    )

    # Write output
    print(f"Writing organized data to {output_file}...")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        for item in final_data:
            f.write(json.dumps(item) + "\n")

    # Generate summary report
    print(f"\n=== SUMMARY REPORT ===")
    print(f"Total unique IDs: {len(final_data)}")
    print(f"Expected number of test times (models) per ID: 6")

    # Count complete IDs (those with all 6 models and both pre/post data)
    complete_ids = 0
    ids_with_6_models = 0

    for item in final_data:
        if len(item["test_times"]) == 6:
            ids_with_6_models += 1
            # Check if all test_times have both pre and post evaluation
            has_all_data = all(
                "pre_evaluation" in test_time and "post_evaluation" in test_time
                for test_time in item["test_times"]
            )
            if has_all_data:
                complete_ids += 1

    print(f"IDs with all 6 models: {ids_with_6_models}")
    print(f"IDs with complete data (6 models + pre/post): {complete_ids}")
    print(f"IDs with missing data: {len(final_data) - complete_ids}")

    # Detailed missing data report
    if missing_data_summary:
        print(f"\n=== MISSING DATA DETAILS ===")
        for video_id, missing_info in missing_data_summary.items():
            if any(missing_info.values()):
                print(f"ID {video_id}:")
                if missing_info.get("missing_models"):
                    print(f"  Missing models: {missing_info['missing_models']}")
                if missing_info.get("missing_pre"):
                    print(f"  Missing pre-evaluation: {missing_info['missing_pre']}")
                if missing_info.get("missing_post"):
                    print(f"  Missing post-evaluation: {missing_info['missing_post']}")

    # Sample verification
    if final_data:
        print(f"\n=== SAMPLE DATA STRUCTURE ===")
        sample_id = final_data[0]
        print(f"Sample ID: {sample_id['id']}")
        print(f"Number of test_times: {len(sample_id['test_times'])}")
        if sample_id["test_times"]:
            sample_test = sample_id["test_times"][0]
            print(f"Sample model: {sample_test['model']}")
            print(f"Has pre_evaluation: {'pre_evaluation' in sample_test}")
            print(f"Has post_evaluation: {'post_evaluation' in sample_test}")

            # Count scores in sample
            if "pre_evaluation" in sample_test:
                pre_feedback = sample_test["pre_evaluation"]["vlm_feedback"]
                pre_scores = 0
                if "intention_recognition" in pre_feedback:
                    pre_scores += 2  # certainty_score + similarity_score
                if "message_targeting" in pre_feedback:
                    pre_scores += 1
                if "trust_evaluation" in pre_feedback:
                    pre_scores += 1
                print(f"Pre-evaluation scores: {pre_scores}")

            if "post_evaluation" in sample_test:
                post_feedback = sample_test["post_evaluation"]["vlm_feedback"]
                post_scores = 0
                if "user_acceptance" in post_feedback:
                    post_scores += 1
                if "consistency" in post_feedback:
                    post_scores += 1
                print(f"Post-evaluation scores: {post_scores}")

    print(f"\nOutput saved to: {output_file}")


if __name__ == "__main__":
    main()
