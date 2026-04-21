import os
import json
import random
import itertools
import requests
from tqdm import tqdm
import yaml
import tiktoken

# --- 1. Load configuration files ---
with open("config/base_config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

with open("prompts/scene_key_factors/first_level_factor.json", "r") as f:
    first_level_factors = json.load(f)


with open("prompts/scene_key_factors/scenarios_reference.json", "r") as f:
    reference_scenarios = json.load(f)

with open("prompts/scene_key_factors/scenarios_viewer_reference.json", "r") as f:
    viewer_reference_scenarios = json.load(f)

# Claude API configuration
CLAUDE_API_KEY = CONFIG["anthropic_api_key"]
CLAUDE_MODEL = "claude-3-5-haiku-latest"
CLAUDE_BASE_URL = CONFIG["anthropic_base_url"]

# Define different models and parameters for different tasks
GENERATOR_MODEL = CLAUDE_MODEL
GENERATOR_TEMPERATURE = 1.0
OUTPUT_PATH = f"out/synthesized_scenes/basic_scenes/scenes_{GENERATOR_MODEL.replace('/', '_')}.jsonl"

# Cost tracking configuration
TOKEN_PRICES = CONFIG[f"token_{GENERATOR_MODEL}"]  # per 1M tokens
ENCODING = tiktoken.get_encoding("cl100k_base")  # Approximation for Claude tokens

# Cost tracking settings
BATCH_SIZE = 10  # Save progress every N scenarios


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


# --- 3. Token counting and cost calculation ---
def count_tokens(text):
    """Approximate token count using tiktoken"""
    return len(ENCODING.encode(text))


def calculate_cost(input_tokens, output_tokens):
    """Calculate cost based on token usage"""
    input_cost = (input_tokens / 1_000_000) * TOKEN_PRICES["input"]
    output_cost = (output_tokens / 1_000_000) * TOKEN_PRICES["output"]
    return input_cost + output_cost


# --- 4. Claude API call function ---
def call_claude(prompt, model_name, temperature):
    """Claude API call function with cost tracking"""
    headers = {
        "Content-Type": "application/json",
        "x-api-key": CLAUDE_API_KEY,
        "anthropic-version": "2023-06-01",
    }

    payload = {
        "model": model_name,
        "max_tokens": 4096,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }

    # Count input tokens
    input_tokens = count_tokens(prompt)

    try:
        response = requests.post(CLAUDE_BASE_URL, headers=headers, json=payload)
        response.raise_for_status()

        response_data = response.json()
        content = response_data["content"][0]["text"]

        # Count output tokens
        output_tokens = count_tokens(content)

        # Calculate cost
        cost = calculate_cost(input_tokens, output_tokens)

        print(
            f"\n--- Claude ({model_name} | temp: {temperature}) ---"
            f"\nTokens - Input: {input_tokens:,}, Output: {output_tokens:,}"
            f"\nCost: ${cost:.4f}"
            f"\n{content}\n--------------------"
        )

        return content.strip(), input_tokens, output_tokens, cost

    except requests.exceptions.RequestException as e:
        print(f"Claude API request failed: {e}")
        raise
    except KeyError as e:
        print(f"Unexpected response format: {e}")
        print(f"Response: {response.text}")
        raise


# --- 5. Main generation logic with cost tracking ---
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

    # Cost tracking variables
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0
    successful_scenarios = 0

    print(f"Starting generation of {total} scenarios...")

    with open(OUTPUT_PATH, "a", encoding="utf-8") as f, tqdm(
        total=total, desc="Generating scenes"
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
                    scenario_response, input_tokens, output_tokens, cost = call_claude(
                        generation_prompt,
                        model_name=GENERATOR_MODEL,
                        temperature=GENERATOR_TEMPERATURE,
                    )
                    scenario_data = json.loads(scenario_response)

                    # Update cost tracking
                    total_input_tokens += input_tokens
                    total_output_tokens += output_tokens
                    total_cost += cost
                    successful_scenarios += 1

                except Exception as e:
                    print(f"❌ Error during generation: {e}")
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
                    "cost": cost,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }

                f.write(json.dumps(scene_obj, ensure_ascii=False) + "\n")
                f.flush()

                idx += 1
                pbar.update(1)

                # Print cost summary every BATCH_SIZE scenarios
                if successful_scenarios % BATCH_SIZE == 0:
                    avg_cost = total_cost / successful_scenarios
                    print(f"\n📊 Progress: {successful_scenarios}/{total} scenarios")
                    print(f"💰 Total cost so far: ${total_cost:.2f}")
                    print(f"📈 Average cost per scenario: ${avg_cost:.4f}")
                    print(f"🎯 Estimated total cost: ${avg_cost * total:.2f}")

    # Final cost summary
    print(f"\n🏁 Generation Complete!")
    print(f"✅ Successful scenarios: {successful_scenarios}/{total}")
    print(f"📝 Output written to: {OUTPUT_PATH}")
    print(f"\n💰 Final Cost Summary:")
    print(f"   Input tokens: {total_input_tokens:,}")
    print(f"   Output tokens: {total_output_tokens:,}")
    print(f"   Total cost: ${total_cost:.2f}")
    if successful_scenarios > 0:
        print(f"   Average cost per scenario: ${total_cost/successful_scenarios:.4f}")


def main():
    print(
        "Generating structured traffic scenes using single-step process with Claude..."
    )
    generate_scenes()
    print("All generation complete.")


if __name__ == "__main__":
    main()
