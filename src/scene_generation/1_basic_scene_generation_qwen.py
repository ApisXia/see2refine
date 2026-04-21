import os
import json
import random
import itertools
from openai import OpenAI
from tqdm import tqdm
import yaml

# --- 1. Load configuration files ---
with open("config/base_config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

with open("prompts/scene_key_factors/first_level_factor.json", "r") as f:
    first_level_factors = json.load(f)


with open("prompts/scene_key_factors/scenarios_reference.json", "r") as f:
    reference_scenarios = json.load(f)

with open("prompts/scene_key_factors/scenarios_viewer_reference.json", "r") as f:
    viewer_reference_scenarios = json.load(f)

# LLM client - using OpenAI client for ModelScope API
client = OpenAI(
    api_key=CONFIG["model_scope_api_key_yang"],
    base_url=CONFIG["model_scope_base_url"],
)

# Define different models and parameters for different tasks
GENERATOR_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"
GENERATOR_TEMPERATURE = 1
GENERATOR_USE_STREAMING = True  # Control whether to use streaming for the generator
OUTPUT_PATH = f"out/synthesized_scenes/basic_scenes/scenes_{GENERATOR_MODEL.replace('/', '_')}.jsonl"


# --- 2. Build prompts for "generation model" ---
def build_generation_prompt(
    first_level_combination, emitter_reference, receiver_reference
):
    """Build prompts for scenario generation (Creator LLM)"""
    # Load the prompt template
    with open("prompts/scene_generation/basic_scene_gen_prompt.txt", "r") as f:
        prompt_template = f.read()

    # Build compulsory factors section
    compulsory_parts = [
        "**Core Scenario Factors (Compulsory):**",
        "You MUST include these factors in your scenario.",
    ]
    for factor, value in first_level_combination.items():
        factor_data = first_level_factors[factor]
        option_description = ""
        # Find the specific description for this option value
        for opt in factor_data["options"]:
            if isinstance(opt, dict) and opt.get("value") == value:
                option_description = opt.get("description")
                break

        # Use the specific option description if found, otherwise fall back to the main factor description
        description_to_use = option_description or factor_data["description"]
        compulsory_parts.append(
            f"- {factor}: '{value}' (Description: {description_to_use})"
        )

    # Fill in the template
    prompt = prompt_template.format(
        compulsory_factors_section="\n".join(compulsory_parts),
        emitter_reference=emitter_reference,
        receiver_reference=receiver_reference,
    )

    return prompt


# --- 3. Refactored LLM call function with streaming support ---
def call_llm(
    prompt, model_name, temperature, response_format_type="text", use_streaming=False
):
    """Generic LLM call function with streaming support"""
    params = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }

    if not use_streaming:
        if response_format_type == "json_object":
            params["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**params)
        content = response.choices[0].message.content
        print(
            f"\n--- LLM ({model_name} | temp: {temperature} | {response_format_type}) Output ---\n{content}\n--------------------"
        )
        return content.strip()
    else:
        # Streaming output for generation model
        params["stream"] = True
        # Disable thinking mode in the code
        extra_body = {"enable_thinking": False}

        result = client.chat.completions.create(**params, extra_body=extra_body)

        answer_content = ""

        print(f"\n--- LLM Streaming ({model_name} | temp: {temperature}) ---")

        for chunk in result:
            answer_chunk = getattr(chunk.choices[0].delta, "content", None)

            if answer_chunk:
                print(answer_chunk, end="", flush=True)
                answer_content += answer_chunk

        print("\n--------------------")
        return answer_content.strip()


# --- 4. Resume helper function ---
def count_completed_scenes():
    """Count how many scenes have already been generated"""
    if not os.path.exists(OUTPUT_PATH):
        return 0

    try:
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except:
        return 0


# --- 5. Single-step generation logic with resume support ---
def generate_scenes():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # All first_level_factors are now compulsory
    compulsory_factors = first_level_factors

    compulsory_options_map = {}
    for k, v in compulsory_factors.items():
        # All factors now have options
        compulsory_options_map[k] = [
            opt["value"] if isinstance(opt, dict) else opt for opt in v["options"]
        ]

    all_combinations = list(
        itertools.product(
            *(compulsory_options_map[k] for k in compulsory_factors.keys())
        )
    )

    gen_times = 1
    total = len(all_combinations) * gen_times

    # Check for existing scenes and resume from where we left off
    completed_scenes = count_completed_scenes()
    if completed_scenes > 0:
        print(
            f"Found {completed_scenes} existing scenes. Resuming from scene {completed_scenes + 1}/{total}"
        )

    idx = completed_scenes + 1
    scenes_to_skip = completed_scenes

    with open(OUTPUT_PATH, "a", encoding="utf-8") as f, tqdm(
        total=total, desc="Generating scenes (single-step)", initial=completed_scenes
    ) as pbar:
        for comb in all_combinations:
            first_level_combination = dict(zip(compulsory_factors.keys(), comb))

            for _ in range(gen_times):
                # Skip scenes that were already generated
                if scenes_to_skip > 0:
                    scenes_to_skip -= 1
                    continue
                # Select paired references (same index for same communication event)
                ref_index = random.randint(
                    0,
                    min(len(reference_scenarios), len(viewer_reference_scenarios)) - 1,
                )
                emitter_ref = reference_scenarios[ref_index]["description"]
                receiver_ref = viewer_reference_scenarios[ref_index]["description"]

                # --- Generate Scenario Text ---
                print(f"\n--- Generating scene {idx}/{total} ---")
                generation_prompt = build_generation_prompt(
                    first_level_combination,
                    emitter_ref,
                    receiver_ref,
                )
                try:
                    scenario_response = call_llm(
                        generation_prompt,
                        model_name=GENERATOR_MODEL,
                        temperature=GENERATOR_TEMPERATURE,
                        response_format_type="json_object",
                        use_streaming=GENERATOR_USE_STREAMING,
                    )
                    scenario_data = json.loads(scenario_response)
                except Exception as e:
                    print(f"An error occurred during generation: {e}")
                    pbar.update(1)
                    idx += 1
                    continue  # Skip to next iteration on generation error

                # --- Save Generated Scenario ---
                scene_obj = {
                    "id": idx,
                    "communication_format": first_level_combination[
                        "communication_format"
                    ],
                    "emitter": first_level_combination[
                        "communication_partner(emitter)"
                    ],
                    "receiver": first_level_combination[
                        "communication_partner(receiver)"
                    ],
                    "message_type": first_level_combination["message_type"],
                    "direction": first_level_combination["direction"],
                    "safety_implications": first_level_combination[
                        "safety_implications"
                    ],
                    "emitter_scenario": scenario_data.get(
                        "emitter_scenario", ""
                    ).strip(),
                    "receiver_scenario": scenario_data.get(
                        "receiver_scenario", ""
                    ).strip(),
                    "model_used": GENERATOR_MODEL,
                }

                f.write(json.dumps(scene_obj, ensure_ascii=False) + "\n")
                f.flush()

                idx += 1
                pbar.update(1)

    print(f"\nSingle-step structured scenes written to {OUTPUT_PATH}")


def main():
    print("Generating structured traffic scenes using single-step process...")
    generate_scenes()
    print("All generation complete.")


if __name__ == "__main__":
    main()
