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

# --- 2. Initialize Azure OpenAI Client ---
# Create a thread-local client to avoid sharing connections
thread_local = threading.local()


def get_client():
    """Get thread-local Azure OpenAI client"""
    if not hasattr(thread_local, "client"):
        thread_local.client = AzureOpenAI(
            api_key=CONFIG.get("azure_openai_api_key"),
            api_version="2024-12-01-preview",
            azure_endpoint=CONFIG.get("azure_openai_endpoint"),
            timeout=120.0,  # 2 minute timeout
        )
    return thread_local.client


# Define models from config, with sensible defaults
GENERATION_MODEL = "gpt-4.1"
EXTRACTION_MODEL = "gpt-4.1-mini"
GENERATION_TEMPERATURE = 0.7
EXTRACTION_TEMPERATURE = 0.1

# --- 3. Constants and File Paths ---
INPUT_SCENES_FILE = "out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl"
EYES_DESCRIPTION_PROMPT_FILE = "prompts/eHMI_description/eyes_description.txt"
OUTPUT_FILE = (
    f"out/sft_stage_action_designs/actions_{GENERATION_MODEL.replace('.', '-')}.jsonl"
)
MAX_RETRIES = 5
NUM_THREADS = 8


# Thread-safe file writing
write_lock = threading.Lock()
progress_lock = threading.Lock()


# --- 4. Pydantic Models for Validation ---
class EyeAction(pydantic.BaseModel):
    angle: int
    distance: float
    speed: float

    @field_validator("distance")
    def distance_must_be_in_range(cls, v):
        if not -1.0 <= v <= 1.0:
            raise ValueError(f"distance must be between -1.0 and 1.0, but got {v}")
        return v

    @field_validator("angle")
    def angle_must_be_in_range(cls, v):
        if not 0 <= v <= 355:
            raise ValueError(f"angle must be between 0 and 355, but got {v}")
        return v

    @field_validator("speed")
    def speed_must_be_in_range(cls, v):
        if not 0.5 <= v <= 2.0:
            raise ValueError(f"speed must be between 0.5 and 2.0, but got {v}")
        return v


class FormattedResponse(pydantic.BaseModel):
    actions: List[EyeAction]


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
    with open(EYES_DESCRIPTION_PROMPT_FILE, "r", encoding="utf-8") as f:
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
  {{"angle": int, "distance": float, "speed": float}},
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
                f"[Thread-{thread_id}] Scene {scene.get('id', 'N/A')} - Attempt {attempt + 1}/{MAX_RETRIES}: Generating..."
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
                    f"[Thread-{thread_id}] Scene {scene.get('id', 'N/A')} - Validation failed on attempt {attempt + 1}."
                )

        except Exception as e:
            print(
                f"[Thread-{thread_id}] Scene {scene.get('id', 'N/A')} - Error on attempt {attempt + 1}: {e}"
            )
            if attempt + 1 == MAX_RETRIES:
                print(
                    f"[Thread-{thread_id}] Scene {scene.get('id', 'N/A')} - Max retries reached."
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
        f"Starting eHMI Eye Action Generation Pipeline (Multithreaded - {NUM_THREADS} threads)..."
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
    unprocessed_scenes = [
        scene for scene in scenes if scene.get("id") not in processed_ids
    ]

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
            scene_id = scene.get("id", "N/A")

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

            except Exception as e:
                print(f"Exception processing scene {scene_id}: {e}")
                failed_count += 1
                pbar.update(1)

    print(f"\nEye action generation completed:")
    print(f"  - Total processed: {len(scenes)}")
    print(f"  - Successful: {successful_count}")
    print(f"  - Failed: {failed_count}")
    print(f"  - Results written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
