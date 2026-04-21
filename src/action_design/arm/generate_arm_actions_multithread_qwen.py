import os
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

from openai import OpenAI, AzureOpenAI
from tqdm import tqdm
import pydantic
from pydantic import field_validator
import yaml

# --- 1. Load Configuration ---
try:
    with open("config/base_config.yaml", "r") as f:
        CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    print(
        "Error: 'config/base_config.yaml' not found. Please ensure the config file exists."
    )
    exit(1)

# --- 2. API Configuration ---
# Multiple ModelScope API keys for load balancing
MODELSCOPE_API_KEYS = [
    CONFIG["model_scope_api_key"],
    CONFIG["model_scope_api_key_gao"],
    CONFIG["model_scope_api_key_hei"],
    CONFIG["model_scope_api_key_yang"],
    CONFIG["model_scope_api_key_wang"],
]
MODELSCOPE_BASE_URL = CONFIG["model_scope_base_url"]

# Thread-local storage for Qwen clients
qwen_thread_local = threading.local()

# Azure OpenAI for extraction (thread-local)
thread_local = threading.local()


def get_azure_client():
    """Get thread-local Azure OpenAI client for extraction"""
    if not hasattr(thread_local, "client"):
        thread_local.client = AzureOpenAI(
            api_key=CONFIG["azure_openai_api_key"],
            api_version="2024-12-01-preview",
            azure_endpoint=CONFIG["azure_openai_endpoint"],
            timeout=120.0,
        )
    return thread_local.client


# Define models from config, with sensible defaults
GENERATION_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"
EXTRACTION_MODEL = "gpt-4.1-mini"  # Use cheaper GPT for JSON extraction
GENERATION_TEMPERATURE = 0.7
EXTRACTION_TEMPERATURE = 0.1

# --- 3. Constants and File Paths ---
INPUT_SCENES_FILE = (
    "out/synthesized_scenes/selected_scenes/basic_scenes_downsampled.jsonl"
)
ARM_DESCRIPTION_PROMPT_FILE = "prompts/eHMI_description/arm_description.txt"
OUTPUT_FILE = f"out/sft_stage_action_designs/arm/actions_{GENERATION_MODEL.replace('/', '_')}.jsonl"
MAX_RETRIES = 5
NUM_THREADS = 10  # 2 threads per ModelScope API key

# Thread-safe file writing
write_lock = threading.Lock()
progress_lock = threading.Lock()
completed_count = 0


# --- 4. Pydantic Models for Validation ---
class ArmAction(pydantic.BaseModel):
    shoulder_spin: int
    shoulder_upperarm: int
    upperarm_forearm: int
    forearm_hand: int
    hand_finger: str
    speed: float

    @field_validator("shoulder_spin")
    def shoulder_spin_must_be_in_range(cls, v):
        if not -180 <= v <= 180 or v % 5 != 0:
            raise ValueError(
                f"shoulder_spin must be in [-90, 90] in 5° steps, but got {v}"
            )
        return v

    @field_validator("shoulder_upperarm")
    def shoulder_upperarm_must_be_in_range(cls, v):
        if not -60 <= v <= 60 or v % 5 != 0:
            raise ValueError(
                f"shoulder_upperarm must be in [-60, 60] in 5° steps, but got {v}"
            )
        return v

    @field_validator("upperarm_forearm")
    def upperarm_forearm_must_be_in_range(cls, v):
        if not -120 <= v <= 120 or v % 5 != 0:
            raise ValueError(
                f"upperarm_forearm must be in [-120, 120] in 5° steps, but got {v}"
            )
        return v

    @field_validator("forearm_hand")
    def forearm_hand_must_be_in_range(cls, v):
        if not -60 <= v <= 60 or v % 5 != 0:
            raise ValueError(
                f"forearm_hand must be in [-60, 60] in 5° steps, but got {v}"
            )
        return v

    @field_validator("hand_finger")
    def hand_finger_must_be_valid(cls, v):
        if v not in ["open", "close"]:
            raise ValueError(f"hand_finger must be 'open' or 'close', but got {v}")
        return v

    @field_validator("speed")
    def speed_must_be_in_range(cls, v):
        if not 0.5 <= v <= 2.0:
            raise ValueError(f"speed must be between 0.5 and 2.0, but got {v}")
        return v

    @pydantic.model_validator(mode="after")
    def check_mechanical_constraint(cls, values):
        """Critical constraint: Absolute sum of shoulder-upperarm and upperarm-forearm must not exceed 120°"""
        shoulder_upperarm = values.shoulder_upperarm
        upperarm_forearm = values.upperarm_forearm
        absolute_sum = abs(shoulder_upperarm + upperarm_forearm)

        if absolute_sum > 120:
            raise ValueError(
                f"Mechanical constraint violated: |shoulder_upperarm + upperarm_forearm| = "
                f"|{shoulder_upperarm} + {upperarm_forearm}| = {absolute_sum} > 120°"
            )
        return values


class FormattedResponse(pydantic.BaseModel):
    actions: List[ArmAction]


# --- 5. Core Functions ---
def load_scenes(filepath: str) -> List[Dict[str, Any]]:
    """Loads scene descriptions from a JSONL file."""
    if not os.path.exists(filepath):
        print(f"Error: Input file not found at {filepath}")
        return []

    scenes = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                scenes.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed line in {filepath}: {line.strip()}")
    return scenes


def get_prompts() -> str:
    """Loads the system prompt for generation."""
    with open(ARM_DESCRIPTION_PROMPT_FILE, "r", encoding="utf-8") as f:
        generation_prompt = f.read()
    return generation_prompt


def get_qwen_client(thread_id: int):
    """Get thread-specific Qwen client based on thread ID."""
    if not hasattr(qwen_thread_local, "client"):
        # Assign API key based on thread ID
        api_key_index = thread_id // 2  # 2 threads per API key
        api_key = MODELSCOPE_API_KEYS[api_key_index]

        qwen_thread_local.client = OpenAI(
            api_key=api_key,
            base_url=MODELSCOPE_BASE_URL,
        )
        qwen_thread_local.api_key_index = api_key_index

        print(f"[Thread-{thread_id}] Using ModelScope API key #{api_key_index}")

    return qwen_thread_local.client


def call_qwen(
    prompt: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
    thread_id: int,
) -> str:
    """Qwen API call function using ModelScope API with thread-specific key."""
    client = get_qwen_client(thread_id)

    # Combine system and user messages for Qwen
    full_prompt = f"{system_prompt}\n\nUser: {prompt}"

    params = {
        "model": model_name,
        "messages": [{"role": "user", "content": full_prompt}],
        "temperature": temperature,
    }

    # Retry up to 3 times for rate limit/API errors
    MAX_API_RETRIES = 3
    for api_attempt in range(MAX_API_RETRIES):
        try:
            response = client.chat.completions.create(**params)
            content = response.choices[0].message.content
            return content.strip()
        except Exception as e:
            if api_attempt + 1 == MAX_API_RETRIES:
                print(
                    f"[Thread-{thread_id}] API failed after {MAX_API_RETRIES} attempts: {e}"
                )
                raise RuntimeError(
                    f"ModelScope API failed after {MAX_API_RETRIES} attempts: {e}"
                )
            else:
                print(
                    f"[Thread-{thread_id}] API attempt {api_attempt + 1} failed: {e}. Retrying..."
                )
                time.sleep(2**api_attempt)  # Exponential backoff


def call_gpt(
    prompt: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
    response_format_type: str = "text",
) -> str:
    """GPT API call function for extraction (cheaper)"""
    client = get_azure_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    params = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format_type == "json_object":
        params["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**params)
    content = response.choices[0].message.content
    return content.strip()


def extract_and_validate_json(full_response: str) -> tuple[List[Dict[str, Any]], str]:
    """Extract JSON from full response and validate it."""
    # Try multiple possible section markers (Qwen might format differently)
    possible_markers = [
        "Designed Actions:",
        "Actions:",
        "Designed Actions",
        "Final Actions:",
        "Action List:",
    ]

    actions_part = None
    used_marker = None

    for marker in possible_markers:
        if marker in full_response:
            actions_part = full_response.split(marker)[-1].strip()
            used_marker = marker
            break

    # Fallback: try to find any JSON block in the response
    if not actions_part:
        import re

        # Look for JSON blocks with "actions" key
        json_pattern = r'\{[^{}]*"actions"\s*:\s*\[[^\]]*\][^{}]*\}'
        json_match = re.search(json_pattern, full_response, re.DOTALL)
        if json_match:
            actions_part = json_match.group(0)
            used_marker = "JSON fallback"
        else:
            raise ValueError(
                f"No recognizable actions section found. Response: {full_response[:300]}..."
            )

    if not actions_part:
        raise ValueError(
            f"Empty actions part after '{used_marker}'. Response: {full_response[:200]}..."
        )

    # Use GPT-4.1-mini to extract correct JSON format from the actions part (cheaper)
    extraction_prompt = f"""Extract the JSON array of actions from the following text. Return ONLY the JSON array with no additional text or explanation.

Input text:
{actions_part}

Expected format:
{{"actions": [
  {{"shoulder_spin": int, "shoulder_upperarm": int, "upperarm_forearm": int, "forearm_hand": int, "hand_finger": string, "speed": float}},
  ...
]}}

JSON:"""

    # Retry extraction up to 3 times if GPT formatting fails
    MAX_EXTRACTION_RETRIES = 3
    for extraction_attempt in range(MAX_EXTRACTION_RETRIES):
        try:
            extracted_json = call_gpt(
                prompt=extraction_prompt,
                system_prompt="You are a JSON extraction assistant. Return only valid JSON, no explanation.",
                model_name=EXTRACTION_MODEL,
                temperature=EXTRACTION_TEMPERATURE,
                response_format_type="json_object",
            )

            data = json.loads(extracted_json)
            validated_data = FormattedResponse.model_validate(data)
            return [
                action.model_dump() for action in validated_data.actions
            ], extracted_json

        except (json.JSONDecodeError, pydantic.ValidationError) as e:
            if extraction_attempt + 1 == MAX_EXTRACTION_RETRIES:
                raise ValueError(
                    f"GPT extraction failed after {MAX_EXTRACTION_RETRIES} attempts. Last error: {e}. Extracted: {extracted_json[:100] if 'extracted_json' in locals() else 'None'}..."
                )
            else:
                print(
                    f"GPT extraction attempt {extraction_attempt + 1} failed: {e}. Retrying..."
                )
                time.sleep(1)  # Short delay before retry
        except Exception as e:
            raise ValueError(f"Unexpected extraction error: {e}")


def process_scene(
    scene: Dict[str, Any], generation_prompt_template: str, thread_id: int
) -> Dict[str, Any]:
    """Runs the full pipeline for a single scene in a thread."""

    scene_text = scene["emitter_scenario"]

    generation_user_prompt = f"""Here is your identity and the scenario you need to design actions for:\n"{scene_text}"\n\nBased on the scenario above, provide your detailed design process and the final action list.
    """

    for attempt in range(MAX_RETRIES):
        try:
            print(
                f"[Thread-{thread_id}] Scene {scene['id']} - Attempt {attempt + 1}/{MAX_RETRIES}: Generating..."
            )

            full_response = call_qwen(
                prompt=generation_user_prompt,
                system_prompt=generation_prompt_template,
                model_name=GENERATION_MODEL,
                temperature=GENERATION_TEMPERATURE,
                thread_id=thread_id,
            )

            validated_actions, _ = extract_and_validate_json(full_response)

            if validated_actions:
                print(
                    f"[Thread-{thread_id}] Scene {scene['id']} - Validation successful."
                )
                result_obj = scene.copy()
                result_obj["raw_generation"] = full_response
                result_obj["actions"] = validated_actions
                return result_obj
            else:
                print(
                    f"[Thread-{thread_id}] Scene {scene['id']} - Validation failed on attempt {attempt + 1}."
                )

        except Exception as e:
            print(
                f"[Thread-{thread_id}] Scene {scene['id']} - Error on attempt {attempt + 1}: {e}"
            )
            if attempt + 1 == MAX_RETRIES:
                print(
                    f"[Thread-{thread_id}] Scene {scene['id']} - Max retries reached."
                )
                return None
            time.sleep(2**attempt)

    return None


def write_result_safely(result: Dict[str, Any], output_file: str):
    """Thread-safe result writing"""
    with write_lock:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()


# --- 6. Main Execution ---
def main():
    """Main function to run the action generation pipeline with multithreading."""
    print(
        f"Starting eHMI Arm Action Generation Pipeline (Qwen Multithreaded - {NUM_THREADS} threads)..."
    )

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    scenes = load_scenes(INPUT_SCENES_FILE)
    if not scenes:
        print("No scenes loaded. Exiting.")
        return

    # Check which scenes are already processed
    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    result = json.loads(line)
                    if "id" in result:
                        processed_ids.add(result["id"])
                except json.JSONDecodeError:
                    continue

    # Filter out already processed scenes
    unprocessed_scenes = [scene for scene in scenes if scene["id"] not in processed_ids]

    print(f"Total scenes: {len(scenes)}")
    print(f"Already processed: {len(processed_ids)}")
    print(f"Remaining to process: {len(unprocessed_scenes)}")

    if not unprocessed_scenes:
        print("All scenes already processed. Exiting.")
        return

    scenes = unprocessed_scenes
    generation_prompt = get_prompts()
    total_scenes = len(scenes)

    print(f"Processing {total_scenes} remaining scenes.")

    # Multithreaded processing
    successful_count = 0
    failed_count = 0

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor, tqdm(
        total=len(scenes), desc="Processing Scenes", initial=0
    ) as pbar:

        # Submit all tasks
        future_to_scene = {
            executor.submit(
                process_scene, scene, generation_prompt, i % NUM_THREADS
            ): scene
            for i, scene in enumerate(scenes)
        }

        # Process completed tasks
        for future in as_completed(future_to_scene):
            scene = future_to_scene[future]
            scene_id = scene["id"]

            try:
                result = future.result()
                if result:
                    write_result_safely(result, OUTPUT_FILE)
                    successful_count += 1
                    print(f"Successfully processed and saved scene ID: {scene_id}.")
                else:
                    failed_count += 1
                    print(f"Failed to process scene ID: {scene_id}.")

                # Update completed count and show progress every 10 iterations
                with progress_lock:
                    global completed_count
                    completed_count += 1
                    if completed_count % 10 == 0:
                        print(
                            f"[PROGRESS UPDATE] Completed {completed_count}/{total_scenes} scenes"
                        )

                pbar.update(1)

            except Exception as e:
                print(f"Exception processing scene {scene_id}: {e}")
                failed_count += 1

                # Still update count for failed scenes
                with progress_lock:
                    completed_count += 1
                    if completed_count % 10 == 0:
                        print(
                            f"[PROGRESS UPDATE] Completed {completed_count}/{total_scenes} scenes"
                        )

                pbar.update(1)

    print(f"\nArm action generation completed:")
    print(f"  - Total processed: {len(scenes)}")
    print(f"  - Successful: {successful_count}")
    print(f"  - Failed: {failed_count}")
    print(f"  - Results written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
