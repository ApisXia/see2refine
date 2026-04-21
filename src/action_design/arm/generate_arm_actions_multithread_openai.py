import os
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

from openai import AzureOpenAI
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

# Load pricing configuration
from config.load_config import CONFIG as PRICE_CONFIG

# --- 2. Initialize Azure OpenAI Client ---
# Create a thread-local client to avoid sharing connections
thread_local = threading.local()


def get_client():
    """Get thread-local Azure OpenAI client"""
    if not hasattr(thread_local, "client"):
        thread_local.client = AzureOpenAI(
            api_key=CONFIG["azure_openai_api_key"],
            api_version="2024-12-01-preview",
            azure_endpoint=CONFIG["azure_openai_endpoint"],
            timeout=120.0,  # 2 minute timeout
        )
    return thread_local.client


# Define models from config, with sensible defaults
GENERATION_MODEL = "gpt-4.1"
EXTRACTION_MODEL = "gpt-4.1-mini"
GENERATION_TEMPERATURE = 0.7
EXTRACTION_TEMPERATURE = 0.1

# --- 3. Constants and File Paths ---
INPUT_SCENES_FILE = (
    "out/synthesized_scenes/selected_scenes/basic_scenes_downsampled.jsonl"
)
ARM_DESCRIPTION_PROMPT_FILE = "prompts/eHMI_description/arm_description.txt"
OUTPUT_FILE = f"out/sft_stage_action_designs/arm/actions_{GENERATION_MODEL.replace('.', '-')}.jsonl"
MAX_RETRIES = 5
NUM_THREADS = 8


# Thread-safe file writing and price tracking
write_lock = threading.Lock()
progress_lock = threading.Lock()
price_lock = threading.Lock()

# Global price tracking variables
total_cost = 0.0
total_input_tokens = 0
total_output_tokens = 0
processed_count = 0


def calculate_price(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate price based on token usage and model pricing"""
    # Map model names to config keys
    model_key_map = {
        "gpt-4.1": "token_gpt-4.1",
        "gpt-4.1-mini": "token_gpt-4.1-mini",
        "gpt-4o": "token_gpt-4o",
        "gpt-4o-mini": "token_gpt-4o-mini",
    }

    model_key = model_key_map.get(model_name)
    if not model_key or model_key not in PRICE_CONFIG:
        print(f"Warning: No pricing info for model {model_name}")
        return 0.0

    pricing = PRICE_CONFIG[model_key]
    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]

    return input_cost + output_cost


def update_price_tracking(model_name: str, input_tokens: int, output_tokens: int):
    """Thread-safe price tracking update"""
    global total_cost, total_input_tokens, total_output_tokens, processed_count

    cost = calculate_price(model_name, input_tokens, output_tokens)

    with price_lock:
        total_cost += cost
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        processed_count += 1

        # Print cost for each entry and every 100 iterations
        print(
            f"Call {processed_count}: ${cost:.4f} ({model_name}, {input_tokens}+{output_tokens} tokens) | Total: ${total_cost:.4f}"
        )

        if processed_count % 100 == 0:
            print(
                f"=== Checkpoint {processed_count}: ${total_cost:.4f} total, {total_input_tokens:,}+{total_output_tokens:,} tokens ==="
            )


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


def call_llm(
    prompt: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
    response_format_type: str = "text",
) -> str:
    """Generic synchronous LLM call function, adapted for Azure with thread-local client."""
    client = get_client()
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

    # Track token usage and cost
    if hasattr(response, "usage") and response.usage:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        update_price_tracking(model_name, input_tokens, output_tokens)

    return content.strip()


def extract_and_validate_json(full_response: str) -> tuple[List[Dict[str, Any]], str]:
    """Extract JSON from full response and validate it."""
    # Split by "Designed Actions:" and get the JSON part
    if "Designed Actions:" not in full_response:
        raise ValueError("No 'Designed Actions:' section found in response")

    actions_part = full_response.split("Designed Actions:")[-1].strip()

    if not actions_part:
        raise ValueError(
            f"Empty part after 'Designed Actions:'. Full response: {full_response[:200]}..."
        )

    # Use GPT-4.1-mini to extract correct JSON format from the actions part
    extraction_prompt = f"""Extract the JSON array of actions from the following text. Return ONLY the JSON array with no additional text or explanation.

Input text:
{actions_part}

Expected format:
{{"actions": [
  {{"shoulder_spin": int, "shoulder_upperarm": int, "upperarm_forearm": int, "forearm_hand": int, "hand_finger": string, "speed": float}},
  ...
]}}

JSON:"""

    try:
        extracted_json = call_llm(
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
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to decode extracted JSON: {e}. Extracted: {extracted_json[:100]}..."
        )
    except pydantic.ValidationError as e:
        raise ValueError(f"Pydantic validation failed: {e}")
    except Exception as e:
        raise ValueError(f"Unexpected validation error: {e}")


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

            full_response = call_llm(
                prompt=generation_user_prompt,
                system_prompt=generation_prompt_template,
                model_name=GENERATION_MODEL,
                temperature=GENERATION_TEMPERATURE,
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

        except Exception:
            print(
                f"[Thread-{thread_id}] Scene {scene['id']} - Error on attempt {attempt + 1}"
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


# --- 7. Main Execution ---
def main():
    """Main function to run the action generation pipeline with multithreading."""
    print(
        f"Starting eHMI Arm Action Generation Pipeline (Multithreaded - {NUM_THREADS} threads)..."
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

    # Estimate expected total cost
    # Estimate tokens per scene (rough approximation)
    avg_prompt_tokens = 1500  # System prompt + user prompt
    avg_response_tokens = 800  # Response tokens

    # Each scene uses 2 API calls (generation + extraction)
    total_api_calls = total_scenes * 2

    generation_cost = (
        calculate_price(GENERATION_MODEL, avg_prompt_tokens, avg_response_tokens)
        * total_scenes
    )
    extraction_cost = (
        calculate_price(
            EXTRACTION_MODEL, avg_prompt_tokens // 2, avg_response_tokens // 4
        )
        * total_scenes
    )

    expected_total_cost = generation_cost + extraction_cost

    print(f"\n=== Cost Estimation ===")
    print(f"Expected API calls: {total_api_calls:,}")
    print(f"Estimated total cost: ${expected_total_cost:.4f}")
    print("=" * 30)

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

                pbar.update(1)

            except Exception:
                print(f"Exception processing scene {scene_id}")
                failed_count += 1
                pbar.update(1)

    print(f"\nArm action generation completed:")
    print(f"  - Total processed: {len(scenes)}")
    print(f"  - Successful: {successful_count}")
    print(f"  - Failed: {failed_count}")
    print(f"  - Results written to: {OUTPUT_FILE}")

    # Final cost summary
    print(f"\n=== Final Cost Summary ===")
    print(f"Total API calls made: {processed_count}")
    print(f"Total input tokens: {total_input_tokens:,}")
    print(f"Total output tokens: {total_output_tokens:,}")
    print(f"Total actual cost: ${total_cost:.4f}")
    if expected_total_cost > 0:
        print(f"Expected cost was: ${expected_total_cost:.4f}")
        print(f"Cost difference: ${total_cost - expected_total_cost:.4f}")
    print("=" * 30)


if __name__ == "__main__":
    main()
