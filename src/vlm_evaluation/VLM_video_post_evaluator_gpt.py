#!/usr/bin/env python3
"""
Batch Video Evaluator for eHMI animations using GPT-4.1 with structured output
"""

import re
import json
import time
import argparse
import base64
from pathlib import Path
from typing import List, Dict, Any
from PIL import Image
from decord import VideoReader, cpu
from pydantic import BaseModel, Field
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

# Global variables for prompts
SYSTEM_PROMPT = "prompts/vlm_evaluate/post_get_gt/system_prompt.txt"
USER_PROMPT = "prompts/vlm_evaluate/post_get_gt/user_prompt.txt"


# Pydantic models for validation
class EvaluationScore(BaseModel):
    score: int = Field(..., ge=1, le=9)
    reason: str


class CombinedEvaluation(BaseModel):
    user_acceptance: EvaluationScore
    consistency: EvaluationScore


def parse_evaluation_response(response: str) -> Dict[str, Any]:
    """Parse the combined evaluation response JSON with OpenAI backup"""
    try:
        # Extract JSON from response if it's wrapped in markdown
        json_match = re.search(r"```json\s*({.*?})\s*```", response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON object in the response
            json_match = re.search(r"{.*}", response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                raise ValueError(f"No JSON found in response: {response}")

        # Parse and validate with Pydantic
        data = json.loads(json_str)
        evaluation = CombinedEvaluation(**data)
        return evaluation.model_dump()

    except Exception as parse_error:
        print(f"❌ Direct parsing failed: {parse_error}")
        print("🔄 Using OpenAI backup parser...")

        expected_format = """{
  "user_acceptance": {"score": 1-9, "reason": "explanation"},
  "consistency": {"score": 1-9, "reason": "explanation"}
}"""

        parse_prompt = f"""Extract evaluation data from this response and format as valid JSON.
Expected format:
{expected_format}
Response to parse:
{response}
Return ONLY valid JSON, no other text."""

        parse_response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": parse_prompt}],
            temperature=0.1,
            max_tokens=2000,
        )

        parsed_json_str = parse_response.choices[0].message.content.strip()
        if parsed_json_str.startswith("```json"):
            parsed_json_str = parsed_json_str[7:-3].strip()
        elif parsed_json_str.startswith("```"):
            parsed_json_str = parsed_json_str[3:-3].strip()

        parsed_data = json.loads(parsed_json_str)
        evaluation = CombinedEvaluation(**parsed_data)
        print("✅ Successfully parsed with OpenAI backup")
        return evaluation.model_dump()


def extract_frames_from_video(video_path: str) -> tuple[List[str], float]:
    """Extract frames from video with 1/2 downsampling first, then 50 frames max"""
    import io

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr)
    fps = float(vr.get_avg_fps())

    # Calculate video duration in seconds
    duration_seconds = max_frame / fps

    # First, downsample by 1/2 (take every 2nd frame)
    frame_indices = list(range(0, max_frame, 1))

    # Then limit to 50 frames maximum if needed
    if len(frame_indices) > 50:
        # Further downsample to get <= 50 frames
        step = len(frame_indices) // 50
        frame_indices = frame_indices[::step][:50]

    frames_b64 = []
    for idx in frame_indices:
        img = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
        # Resize image to reduce token usage
        img = img.resize((512, 512))

        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        frames_b64.append(img_base64)

    return frames_b64, duration_seconds


def load_scenario_data(jsonl_path: str) -> Dict[int, Dict[str, Any]]:
    """Load scenario data and create lookup by id"""
    scenarios = {}
    with open(jsonl_path, "r") as f:
        for line in f:
            scenario = json.loads(line.strip())
            key = scenario["id"]
            # Remove raw_generation to save space
            if "raw_generation" in scenario:
                del scenario["raw_generation"]
            scenarios[key] = scenario
    return scenarios


def evaluate_video(
    video_path: str,
    scenario_data: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    ehmi_description: str,
) -> Dict[str, Any]:
    """Evaluate a single video using GPT-4.1-mini"""
    inference_start_time = time.time()

    # Initialize token tracking variables
    input_tokens = 0
    output_tokens = 0
    frames_b64 = []

    try:
        # Extract frames from video
        frames_b64, duration_seconds = extract_frames_from_video(video_path)

        # Build the evaluation prompt with scenario context
        receiver_scenario = scenario_data["receiver_scenario"]

        # Extract message from emitter_perspective using robust extraction method
        emitter_perspective = scenario_data["emitter_scenario"]

        # Temporarily replace o'clock to avoid quote interference during extraction
        scene_temp = emitter_perspective.replace("o'clock", "oclock").replace(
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
                    intended_message = possible_msg.replace("oclock", "o'clock")
                else:
                    raise ValueError(
                        f"No quoted or colon-delimited message found in emitter_scenario: {emitter_perspective}"
                    )
            else:
                raise ValueError(
                    f"No quoted or colon-delimited message found in emitter_scenario: {emitter_perspective}"
                )
        else:
            # Restore o'clock in the extracted message
            intended_message = found[-1].replace("oclock", "o'clock")

        # Format system prompt with receiver scenario and eHMI description
        formatted_system_prompt = system_prompt.format(
            receiver_scenario=receiver_scenario, ehmi_short_description=ehmi_description
        )

        # Format user prompt with intended message using safe replacement
        formatted_user_prompt = user_prompt.replace(
            "{intended_message}", intended_message
        )

        # Create messages for GPT-4.1 with video frames
        messages = [
            {"role": "system", "content": formatted_system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{formatted_user_prompt}\n\nThe video is {duration_seconds:.2f} seconds long with {len(frames_b64)} frames shown in sequence below:",
                    }
                ]
                + [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{frame}"},
                    }
                    for frame in frames_b64
                ],
            },
        ]

        # Generate response using GPT-4.1-mini
        response = client.chat.completions.create(
            model="gpt-4.1-mini",  # Use GPT-4.1-mini which supports vision
            messages=messages,
            temperature=0,
            max_tokens=2048,
        )

        response_text = response.choices[0].message.content

        # Extract token usage for cost calculation
        token_usage = response.usage
        input_tokens = token_usage.prompt_tokens
        output_tokens = token_usage.completion_tokens

        # Parse the response
        evaluation_dict = parse_evaluation_response(response_text)

    except Exception as e:
        print(f"❌ Error processing {video_path}: {e}")
        raise e

    inference_time = time.time() - inference_start_time

    # Return only essential results
    result = {
        "video_path": video_path,
        "eval_model": "gpt-4.1-mini",
        "inference_time_seconds": inference_time,
        "frames_processed": len(frames_b64),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "vlm_feedback": evaluation_dict,
    }

    return result


def get_video_files(batch_render_dirs: List[str]) -> List[str]:
    """Get all MP4 files from multiple batch render directories"""
    video_files = []
    for batch_render_dir in batch_render_dirs:
        batch_path = Path(batch_render_dir)
        if not batch_path.exists():
            print(f"⚠️ Warning: Directory {batch_render_dir} does not exist, skipping")
            continue
        for video_file in batch_path.glob("*.mp4"):
            video_files.append(str(video_file))
    return sorted(video_files)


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
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    token_prices: Dict[str, Dict[str, float]],
) -> float:
    """Calculate cost based on token usage"""
    if model_name not in token_prices:
        print(f"⚠️ Warning: No pricing info for model {model_name}")
        return 0.0

    prices = token_prices[model_name]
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


def process_single_video(
    video_path: str,
    scenarios: Dict[int, Dict[str, Any]],
    system_prompt_content: str,
    user_prompt_content: str,
    ehmi_description: str,
    token_prices: Dict[str, Dict[str, float]],
    output_file: str,
) -> Dict[str, Any]:
    """Process a single video (thread worker function)"""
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

        scenario_data = scenarios[video_id]

        # Evaluate video
        result = evaluate_video(
            video_path,
            scenario_data,
            system_prompt_content,
            user_prompt_content,
            ehmi_description,
        )

        # Calculate cost
        video_cost = calculate_cost(
            "gpt-4.1-mini",
            result["input_tokens"],
            result["output_tokens"],
            token_prices,
        )
        result["video_cost"] = video_cost

        # Thread-safe file writing
        with file_write_lock:
            with open(output_file, "a") as f:
                f.write(json.dumps(result) + "\n")

        return result

    except Exception as e:
        return {"error": str(e), "video_path": video_path}


def extract_id_from_filename(filename: str) -> int:
    """Extract ID from filename like 'qwen2_9976.mp4' -> get 9976"""
    try:
        # Remove .mp4 extension and split by underscore, take the last part
        name_without_ext = filename.replace(".mp4", "")
        return int(name_without_ext.split("_")[1])
    except (ValueError, IndexError):
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Batch Video Evaluator for eHMI animations using GPT-4.1"
    )
    parser.add_argument(
        "--scenario_file",
        required=True,
        help="Path to scenario JSONL file (e.g., out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl)",
    )
    parser.add_argument(
        "--videos_folders",
        required=True,
        nargs="+",
        help="List of directories containing video files (e.g., batch_render_docker folder1 folder2)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL file path (gpt_evaluations.jsonl)",
    )
    parser.add_argument(
        "--limit", type=int, help="Limit number of videos to process (for testing)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=18,
        help="Number of threads for parallel processing (default: 4)",
    )
    parser.add_argument(
        "--short",
        choices=["eye", "arm", "lightbar"],
        required=True,
        help="Select eHMI type: eye, arm, or lightbar",
    )

    args = parser.parse_args()

    # Load system and user prompts from global variables
    with open(SYSTEM_PROMPT, "r") as f:
        system_prompt_content = f.read().strip()

    with open(USER_PROMPT, "r") as f:
        user_prompt_content = f.read().strip()

    # Load eHMI description
    with open("prompts/eHMI_description/short.json", "r") as f:
        ehmi_data = json.load(f)
        # Map string choice to index: eye=0, arm=1, lightbar=2
        if args.short == "eye":
            index = 0
        elif args.short == "arm":
            index = 1
        else:  # lightbar
            index = 2
        ehmi_description = ehmi_data[index]["description"]

    # Load scenario data
    print("Loading scenario data...")
    scenarios = load_scenario_data(args.scenario_file)
    print(f"Loaded {len(scenarios)} scenarios")

    # Get video files from all directories
    print(f"Finding video files in {len(args.videos_folders)} directories...")
    video_files = get_video_files(args.videos_folders)
    print(f"Found {len(video_files)} video files across all directories")

    # Apply limit if specified
    if args.limit:
        video_files = video_files[: args.limit]
        print(f"Limited to {len(video_files)} videos for testing")

    print(f"Using GPT-4.1-mini for video evaluation with {args.threads} threads...")

    # Load token prices for cost tracking
    token_prices = load_token_prices()
    print(
        f"💰 GPT-4.1-mini pricing: ${token_prices['gpt-4.1-mini']['input']}/M input tokens, ${token_prices['gpt-4.1-mini']['output']}/M output tokens"
    )

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results for resume functionality
    existing_videos = load_existing_results(args.output)
    if existing_videos:
        print(f"🔄 Resume mode: Found {len(existing_videos)} already processed videos")

    # Filter out already processed videos
    videos_to_process = [v for v in video_files if v not in existing_videos]
    resumed_count = len(video_files) - len(videos_to_process)

    if resumed_count > 0:
        print(f"⏭️ Skipping {resumed_count} already processed videos")

    print(
        f"\nStarting evaluation of {len(videos_to_process)} videos using {args.threads} threads..."
    )
    print(f"Results will be saved to: {args.output}")

    # Multithreaded processing
    processed_count = 0
    skipped_count = 0
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        # Submit all tasks
        future_to_video = {
            executor.submit(
                process_single_video,
                video_path,
                scenarios,
                system_prompt_content,
                user_prompt_content,
                ehmi_description,
                token_prices,
                args.output,
            ): video_path
            for video_path in videos_to_process
        }

        # Process completed tasks
        with tqdm(
            total=len(videos_to_process), desc="Processing videos", unit="video"
        ) as pbar:
            for future in as_completed(future_to_video):
                video_path = future_to_video[future]
                filename = Path(video_path).name

                try:
                    result = future.result()

                    if "error" in result:
                        tqdm.write(f"⚠️ Error processing {filename}: {result['error']}")
                        skipped_count += 1
                    else:
                        processed_count += 1
                        video_cost = result["video_cost"]
                        total_cost += video_cost
                        total_input_tokens += result["input_tokens"]
                        total_output_tokens += result["output_tokens"]

                        # Print scores and cost
                        vlm_feedback = result["vlm_feedback"]
                        if (
                            "user_acceptance" in vlm_feedback
                            and "consistency" in vlm_feedback
                        ):
                            tqdm.write(
                                f"✅ {filename}: UA={vlm_feedback['user_acceptance']['score']}, C={vlm_feedback['consistency']['score']}, ${video_cost:.4f}"
                            )
                        else:
                            tqdm.write(
                                f"⚠️ {filename}: Missing evaluation scores, ${video_cost:.4f}"
                            )

                        # Print cost summary every 100 iterations
                        if processed_count % 100 == 0:
                            avg_cost_per_video = total_cost / processed_count
                            estimated_total_cost = avg_cost_per_video * len(
                                videos_to_process
                            )
                            remaining_videos = len(videos_to_process) - processed_count
                            estimated_remaining_cost = (
                                avg_cost_per_video * remaining_videos
                            )

                            tqdm.write(
                                f"\n📊 === COST SUMMARY (after {processed_count} videos) ==="
                            )
                            tqdm.write(f"💰 Total cost so far: ${total_cost:.2f}")
                            tqdm.write(
                                f"📈 Average cost per video: ${avg_cost_per_video:.4f}"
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

    print(f"\n🎉 Combined evaluation complete!")
    print(f"📊 Processed: {processed_count} videos")
    print(f"⚠️ Skipped: {skipped_count} videos")
    print(f"⏭️ Resumed: {resumed_count} videos")
    print(f"💾 Results saved to: {args.output}")

    # Final cost summary
    if processed_count > 0:
        avg_cost_per_video = total_cost / processed_count
        print(f"\n💰 === FINAL COST SUMMARY ===")
        print(f"💰 Total cost: ${total_cost:.2f}")
        print(f"📈 Average cost per video: ${avg_cost_per_video:.4f}")
        print(
            f"🪙 Total tokens: {total_input_tokens:,} input + {total_output_tokens:,} output"
        )
        print(f"🔢 Total tokens combined: {total_input_tokens + total_output_tokens:,}")
        print("=" * 40)


if __name__ == "__main__":
    main()
