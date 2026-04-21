import os
import json
import random
import itertools
from openai import AzureOpenAI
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

# LLM client
client = AzureOpenAI(
    api_key=CONFIG["azure_openai_api_key"],
    api_version="2025-02-01-preview",
    azure_endpoint=CONFIG["azure_openai_endpoint"],
)

# Define different models and parameters for different tasks
GENERATOR_MODEL = "gpt-4.1"  # "gpt-4o-mini" or "gpt-4.1"
GENERATOR_TEMPERATURE = 1
OUTPUT_PATH = f"out/synthesized_scenes/basic_scenes/scenes_{GENERATOR_MODEL}.jsonl"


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


# --- 3. Refactored LLM call function ---
def call_llm(prompt, model_name, temperature, response_format_type="text"):
    """Generic LLM call function"""
    params = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if response_format_type == "json_object":
        params["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**params)
    content = response.choices[0].message.content
    print(
        f"\n--- LLM ({model_name} | temp: {temperature} | {response_format_type}) Output ---\n{content}\n--------------------"
    )
    return content.strip()


# --- 4. Simplified single-step generation logic ---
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
    idx = 1

    with open(OUTPUT_PATH, "a", encoding="utf-8") as f, tqdm(
        total=total, desc="Generating scenes (single-step)"
    ) as pbar:
        for comb in all_combinations:
            first_level_combination = dict(zip(compulsory_factors.keys(), comb))

            for _ in range(gen_times):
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
