#!/usr/bin/env python3
"""
Post-process VLM evaluations to add intended message similarity scores
"""

import re
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any
from tqdm import tqdm
from openai import AzureOpenAI
from config.load_config import CONFIG
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

client = AzureOpenAI(
    api_key=CONFIG["azure_openai_api_key"],
    api_version="2024-12-01-preview",
    azure_endpoint=CONFIG["azure_openai_endpoint"],
)

SIMILARITY_PROMPT = "prompts/vlm_evaluate/pre_get_gt/intended_score_post_prompt.txt"


def load_scenario_data(jsonl_path: str) -> Dict[int, Dict[str, Any]]:
    """Load scenario data and create lookup by id"""
    scenarios = {}
    with open(jsonl_path, "r") as f:
        for line in f:
            scenario = json.loads(line.strip())
            key = scenario["id"]
            if "raw_generation" in scenario:
                del scenario["raw_generation"]
            scenarios[key] = scenario
    return scenarios


def load_evaluation_data(jsonl_path: str) -> list:
    """Load existing evaluation results"""
    evaluations = []
    with open(jsonl_path, "r") as f:
        for line in f:
            evaluation = json.loads(line.strip())
            evaluations.append(evaluation)
    return evaluations


def extract_intended_message(emitter_scenario: str) -> str:
    """Extract intended message from emitter_scenario using robust extraction method"""
    # Temporarily replace o'clock to avoid quote interference during extraction
    scene_temp = emitter_scenario.replace("o'clock", "oclock").replace(
        "o'clock", "oclock"
    )

    # Remove 's and 's (case insensitive), as well as standalone ' and '
    scene_temp = re.sub(r"(['']s\b)", "", scene_temp, flags=re.IGNORECASE)

    # First look for content wrapped in single quotes (before removing all quotes)
    found = re.findall(r"'([^']+)'", scene_temp)

    # Remove remaining single quotes after extraction
    scene_temp = re.sub(r"[']", "", scene_temp)

    # If no single quote content found, try colon extraction
    if not found:
        idx = scene_temp.rfind(":")
        if idx != -1 and idx + 1 < len(scene_temp):
            possible_msg = scene_temp[idx + 1 :].strip()
            # Consider it a message as long as it's not too short
            if len(possible_msg) > 5:
                # Restore o'clock in the extracted message
                possible_msg = possible_msg.replace("oclock", "o'clock")
                return possible_msg
        raise ValueError(
            f"No quoted or colon-delimited message found in emitter_scenario: {emitter_scenario}"
        )
    else:
        # Restore o'clock in the extracted message
        extracted_msg = found[-1].replace("oclock", "o'clock")
        return extracted_msg


def extract_id_from_filename(filename: str) -> int:
    """Extract ID from filename like 'qwen2_9976.mp4' -> get 9976"""
    try:
        name_without_ext = filename.replace(".mp4", "")
        return int(name_without_ext.split("_")[1])
    except (ValueError, IndexError):
        return None


def evaluate_similarity(
    intended_message: str, interpreted_message: str, prompt_content: str
) -> Dict[str, Any]:
    """Evaluate similarity between intended and interpreted messages"""
    formatted_prompt = prompt_content.replace("{intended_message}", intended_message)
    formatted_prompt = formatted_prompt.replace(
        "{interpreted_message}", interpreted_message
    )

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": formatted_prompt}],
        temperature=0,
        max_tokens=500,
    )

    response_text = response.choices[0].message.content

    # Parse JSON response
    try:
        json_match = re.search(r"```json\s*({.*?})\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r"{.*}", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                raise ValueError(f"No JSON found in response: {response_text}")

        result = json.loads(json_str)
        return {
            "similarity_score": result["similarity_score"],
            "explanation": result["explanation"],
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }

    except Exception as e:
        print(f"❌ Error parsing similarity response: {e}")
        print(f"Response was: {response_text}")
        return {
            "similarity_score": 0.0,
            "explanation": f"Parse error: {str(e)}",
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }


def load_token_prices() -> Dict[str, Dict[str, float]]:
    """Load token prices from config file"""
    with open("config/base_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    token_prices = {}
    for key, value in config.items():
        if key.startswith("token_"):
            model_name = key.replace("token_", "")
            token_prices[model_name] = value

    return token_prices


def calculate_cost(
    input_tokens: int, output_tokens: int, token_prices: Dict[str, Dict[str, float]]
) -> float:
    """Calculate cost based on token usage"""
    if "gpt-4.1-mini" not in token_prices:
        print("⚠️ Warning: No pricing info for gpt-4.1-mini")
        return 0.0

    prices = token_prices["gpt-4.1-mini"]
    input_cost = (input_tokens / 1_000_000) * prices["input"]
    output_cost = (output_tokens / 1_000_000) * prices["output"]

    return input_cost + output_cost


def load_existing_results(output_file: str) -> set:
    """Load existing video paths from output file for resume functionality"""
    existing_videos = set()

    if not Path(output_file).exists():
        return existing_videos

    try:
        with open(output_file, "r") as f:
            for line in f:
                if line.strip():
                    result = json.loads(line.strip())
                    if "video_path" in result:
                        existing_videos.add(result["video_path"])
    except Exception as e:
        print(f"⚠️ Warning: Could not load existing results from {output_file}: {e}")

    return existing_videos


# Thread lock for file writing
file_write_lock = threading.Lock()


def process_single_evaluation(
    evaluation: Dict[str, Any],
    scenarios: Dict[int, Dict[str, Any]],
    prompt_content: str,
    token_prices: Dict[str, Dict[str, float]],
    output_file: str,
) -> Dict[str, Any]:
    """Process a single evaluation entry (thread worker function)"""
    video_path = evaluation["video_path"]
    filename = Path(video_path).name

    try:
        video_id = extract_id_from_filename(filename)

        if video_id is None:
            return {
                "error": f"Cannot extract ID from {filename}",
                "video_path": video_path,
            }

        if video_id not in scenarios:
            return {
                "error": f"No scenario data found for ID={video_id}",
                "video_path": video_path,
            }

        # Check if this evaluation has intention_recognition
        if (
            "vlm_feedback" not in evaluation
            or "intention_recognition" not in evaluation["vlm_feedback"]
        ):
            return {
                "error": f"No intention_recognition found in {filename}",
                "video_path": video_path,
            }

        scenario_data = scenarios[video_id]
        intended_message = extract_intended_message(scenario_data["emitter_scenario"])
        interpreted_message = evaluation["vlm_feedback"]["intention_recognition"][
            "interpreted_message"
        ]

        # Evaluate similarity
        similarity_result = evaluate_similarity(
            intended_message, interpreted_message, prompt_content
        )

        # Add similarity score to the evaluation
        enhanced_evaluation = evaluation.copy()
        enhanced_evaluation["vlm_feedback"]["intention_recognition"][
            "similarity_score"
        ] = similarity_result["similarity_score"]
        enhanced_evaluation["vlm_feedback"]["intention_recognition"][
            "similarity_explanation"
        ] = similarity_result["explanation"]

        # Calculate cost
        cost = calculate_cost(
            similarity_result["input_tokens"],
            similarity_result["output_tokens"],
            token_prices,
        )

        # Thread-safe file writing
        with file_write_lock:
            with open(output_file, "a") as f:
                f.write(json.dumps(enhanced_evaluation) + "\n")

        return {
            "video_path": video_path,
            "similarity_score": similarity_result["similarity_score"],
            "cost": cost,
            "input_tokens": similarity_result["input_tokens"],
            "output_tokens": similarity_result["output_tokens"],
        }

    except Exception as e:
        return {"error": str(e), "video_path": video_path}


def main():
    parser = argparse.ArgumentParser(
        description="Post-process VLM evaluations to add intended message similarity scores"
    )
    parser.add_argument(
        "--evaluation_file",
        required=True,
        help="Input evaluation JSONL file",
    )
    parser.add_argument(
        "--scenario_file",
        required=True,
        help="Scenario JSONL file with intended messages",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=12,
        help="Number of threads for parallel processing",
    )
    parser.add_argument(
        "--limit", type=int, help="Limit number of evaluations to process (for testing)"
    )

    args = parser.parse_args()

    # Generate output filename by adding _intended_scored to the basename
    eval_path = Path(args.evaluation_file)
    output_filename = eval_path.stem + "_intended_scored" + eval_path.suffix
    output_path = eval_path.parent / output_filename

    # Load similarity prompt
    with open(SIMILARITY_PROMPT, "r") as f:
        prompt_content = f.read().strip()

    # Load data
    print("Loading scenario data...")
    scenarios = load_scenario_data(args.scenario_file)
    print(f"Loaded {len(scenarios)} scenarios")

    print("Loading evaluation data...")
    evaluations = load_evaluation_data(args.evaluation_file)
    print(f"Loaded {len(evaluations)} evaluations")

    # Apply limit if specified
    if args.limit:
        evaluations = evaluations[: args.limit]
        print(f"Limited to {len(evaluations)} evaluations for testing")

    # Load token prices
    token_prices = load_token_prices()
    print(
        f"💰 GPT-4.1-mini pricing: ${token_prices['gpt-4.1-mini']['input']}/M input tokens, ${token_prices['gpt-4.1-mini']['output']}/M output tokens"
    )

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results for resume functionality
    existing_videos = load_existing_results(str(output_path))
    if existing_videos:
        print(f"🔄 Resume mode: Found {len(existing_videos)} already processed videos")

    # Filter out already processed evaluations
    evaluations_to_process = [
        e for e in evaluations if e["video_path"] not in existing_videos
    ]
    resumed_count = len(evaluations) - len(evaluations_to_process)

    if resumed_count > 0:
        print(f"⏭️ Skipping {resumed_count} already processed evaluations")

    print(
        f"\nStarting similarity evaluation of {len(evaluations_to_process)} entries using {args.threads} threads..."
    )
    print(f"Results will be saved to: {output_path}")

    # Multi-threaded processing
    processed_count = 0
    skipped_count = 0
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        future_to_evaluation = {
            executor.submit(
                process_single_evaluation,
                evaluation,
                scenarios,
                prompt_content,
                token_prices,
                str(output_path),
            ): evaluation
            for evaluation in evaluations_to_process
        }

        with tqdm(
            total=len(evaluations_to_process),
            desc="Processing evaluations",
            unit="eval",
        ) as pbar:
            for future in as_completed(future_to_evaluation):
                evaluation = future_to_evaluation[future]
                video_path = evaluation["video_path"]
                filename = Path(video_path).name

                try:
                    result = future.result()

                    if "error" in result:
                        tqdm.write(f"⚠️ Error processing {filename}: {result['error']}")
                        skipped_count += 1
                    else:
                        processed_count += 1
                        cost = result["cost"]
                        total_cost += cost
                        total_input_tokens += result["input_tokens"]
                        total_output_tokens += result["output_tokens"]

                        tqdm.write(
                            f"✅ {filename}: similarity={result['similarity_score']:.1f}, ${cost:.4f}"
                        )

                        # Print cost summary every 100 iterations
                        if processed_count % 100 == 0:
                            avg_cost_per_eval = total_cost / processed_count
                            estimated_total_cost = avg_cost_per_eval * len(
                                evaluations_to_process
                            )
                            remaining_evals = (
                                len(evaluations_to_process) - processed_count
                            )
                            estimated_remaining_cost = (
                                avg_cost_per_eval * remaining_evals
                            )

                            tqdm.write(
                                f"\n📊 === COST SUMMARY (after {processed_count} evaluations) ==="
                            )
                            tqdm.write(f"💰 Total cost so far: ${total_cost:.2f}")
                            tqdm.write(
                                f"📈 Average cost per evaluation: ${avg_cost_per_eval:.4f}"
                            )
                            tqdm.write(
                                f"🔮 Estimated total cost: ${estimated_total_cost:.2f}"
                            )
                            tqdm.write(
                                f"⏳ Estimated remaining cost: ${estimated_remaining_cost:.2f}"
                            )
                            tqdm.write(
                                f"🪙 Total tokens used: {total_input_tokens:,} input + {total_output_tokens:,} output"
                            )
                            tqdm.write("=" * 50 + "\n")

                except Exception as e:
                    tqdm.write(f"⚠️ Unexpected error processing {filename}: {e}")
                    skipped_count += 1

                pbar.update(1)

    print(f"\n🎉 Similarity evaluation complete!")
    print(f"📊 Processed: {processed_count} evaluations")
    print(f"⚠️ Skipped: {skipped_count} evaluations")
    print(f"⏭️ Resumed: {resumed_count} evaluations")
    print(f"💾 Results saved to: {output_path}")

    # Final cost summary
    if processed_count > 0:
        avg_cost_per_eval = total_cost / processed_count
        print(f"\n💰 === FINAL COST SUMMARY ===")
        print(f"💰 Total cost: ${total_cost:.2f}")
        print(f"📈 Average cost per evaluation: ${avg_cost_per_eval:.4f}")
        print(
            f"🪙 Total tokens: {total_input_tokens:,} input + {total_output_tokens:,} output"
        )
        print(f"🔢 Total tokens combined: {total_input_tokens + total_output_tokens:,}")
        print("=" * 40)


if __name__ == "__main__":
    main()
