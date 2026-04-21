#!/usr/bin/env python3
"""
DPO Step 1: Generate Actions for DPO Training
Generates action sequences for scenarios using a fine-tuned model.
"""

import ast
import json
import random
import argparse
import os
import csv
from pathlib import Path
from typing import List, Dict, Any, Set
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "action_design", "eyes"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "action_design", "arm"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "action_design", "lightbar"))

from generate_eye_actions_multithread import (
    FormattedResponse as EyeFormattedResponse,
    EyeAction,
)
from generate_arm_actions_multithread_openai import (
    FormattedResponse as ArmFormattedResponse,
    ArmAction,
)
from generate_lightbar_actions_multithread_openai import (
    FormattedResponse as LightbarFormattedResponse,
    LightbarAction,
)
from sft.utils import load_jsonl_file, load_instruction_prompt


def load_training_log_with_metrics(
    training_log_file: Path,
) -> Dict[int, Dict[str, float]]:
    """Load training log with all metrics for importance calculation."""
    metrics = {}
    with open(training_log_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario_id = int(row["id"])
            metrics[scenario_id] = {
                "best_kernel_score": float(row["best_kernel_score"]),
                "worst_score": float(row["worst_score"]),
                "gap": float(row["gap"]),
                "model_count": int(row["model_count"]),
            }
    return metrics


def filter_scenarios_by_metrics(
    scenarios: List[Dict[str, Any]], metrics: Dict[int, Dict[str, float]]
) -> List[Dict[str, Any]]:
    """Filter scenarios to only include those with metrics data."""
    filtered = []
    for scenario in scenarios:
        if scenario["id"] in metrics:
            filtered.append(scenario)
    return filtered


def calculate_importance_scores(
    metrics: Dict[int, Dict[str, float]],
) -> Dict[int, float]:
    """Calculate importance scores using the formula: (M - gap) × worst_score / best_kernel_score² × 0.5^sampling_times"""
    importance_scores = {}

    # Find maximum gap across all scenarios
    max_gap = max(metric["gap"] for metric in metrics.values())

    for scenario_id, metric in metrics.items():
        best_kernel = metric["best_kernel_score"]
        worst_score = metric["worst_score"]
        gap = metric["gap"]
        model_count = metric["model_count"]

        # Calculate sampling times from model_count
        sampling_times = model_count / 6 - 1
        sampling_times = max(0, sampling_times)  # Ensure non-negative

        # Apply importance formula
        importance = (
            (max_gap - gap) * worst_score / (best_kernel**3) * (0.5**sampling_times)
        )

        importance_scores[scenario_id] = max(1e-10, importance)  # Ensure positive

    # Normalize scores so maximum = 1
    max_importance = max(importance_scores.values())
    if max_importance > 0:
        importance_scores = {
            sid: score / max_importance for sid, score in importance_scores.items()
        }

    return importance_scores


def importance_based_sampling(
    scenarios: List[Dict[str, Any]],
    metrics: Dict[int, Dict[str, float]],
    sampling_ratio: float = 0.2,
) -> List[Dict[str, Any]]:
    """Sample scenarios based on importance scores derived from training metrics."""

    # Filter scenarios that have metrics
    scenarios_with_metrics = filter_scenarios_by_metrics(scenarios, metrics)

    if not scenarios_with_metrics:
        print(
            "Warning: No scenarios found with corresponding metrics. Using random sampling."
        )
        return random.sample(
            scenarios, min(int(len(scenarios) * sampling_ratio), len(scenarios))
        )

    # Calculate importance scores
    importance_scores = calculate_importance_scores(metrics)

    # Create arrays for sampling
    scenario_ids = [s["id"] for s in scenarios_with_metrics]
    scores = [importance_scores[sid] for sid in scenario_ids]

    # Normalize scores to probabilities
    scores = np.array(scores)
    probabilities = scores / scores.sum()

    # Calculate number of samples
    n_samples = int(len(scenarios_with_metrics) * sampling_ratio)
    n_samples = min(n_samples, len(scenarios_with_metrics))

    # Sample without replacement based on importance
    sampled_indices = np.random.choice(
        len(scenarios_with_metrics), size=n_samples, replace=False, p=probabilities
    )

    sampled_scenarios = [scenarios_with_metrics[i] for i in sampled_indices]

    print(f"Importance-based sampling: selected {len(sampled_scenarios)} scenarios")
    print(
        f"Average importance score of sampled: {np.mean([importance_scores[s['id']] for s in sampled_scenarios]):.6f}"
    )

    return sampled_scenarios


def plot_sampling_distribution(
    sampled_scenarios: List[Dict[str, Any]],
    metrics: Dict[int, Dict[str, float]],
    output_dir: Path,
    test_name: str,
) -> None:
    """Plot distribution of sampled scenarios' metrics."""

    # Extract metrics for sampled scenarios
    sampled_ids = [s["id"] for s in sampled_scenarios]
    best_scores = [metrics[sid]["best_kernel_score"] for sid in sampled_ids]
    worst_scores = [metrics[sid]["worst_score"] for sid in sampled_ids]
    gaps = [metrics[sid]["gap"] for sid in sampled_ids]

    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Distribution of Sampled Scenarios Metrics - {test_name}", fontsize=16
    )

    # Plot best_kernel_score distribution
    axes[0].hist(best_scores, bins=20, alpha=0.7, color="blue", edgecolor="black")
    axes[0].set_title("Best Kernel Score Distribution")
    axes[0].set_xlabel("Best Kernel Score")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(True, alpha=0.3)

    # Plot gap distribution
    axes[1].hist(gaps, bins=20, alpha=0.7, color="green", edgecolor="black")
    axes[1].set_title("Gap Distribution")
    axes[1].set_xlabel("Gap")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    # Plot worst_score distribution
    axes[2].hist(worst_scores, bins=20, alpha=0.7, color="red", edgecolor="black")
    axes[2].set_title("Worst Score Distribution")
    axes[2].set_xlabel("Worst Score")
    axes[2].set_ylabel("Frequency")
    axes[2].grid(True, alpha=0.3)

    # Add statistics text
    stats_text = (
        f"Sampled: {len(sampled_scenarios)} scenarios\n"
        f"Best Score: μ={np.mean(best_scores):.2f}, σ={np.std(best_scores):.2f}\n"
        f"Gap: μ={np.mean(gaps):.2f}, σ={np.std(gaps):.2f}\n"
        f"Worst Score: μ={np.mean(worst_scores):.2f}, σ={np.std(worst_scores):.2f}"
    )

    fig.text(
        0.02,
        0.02,
        stats_text,
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.tight_layout()

    # Save plot
    plot_path = output_dir / test_name / f"sampling_distribution_{test_name}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Sampling distribution plot saved to: {plot_path}")


def sample_scenarios(
    scenarios: List[Dict[str, Any]], n_samples: int
) -> List[Dict[str, Any]]:
    """Sample n random scenarios from the list (fallback function)."""
    if len(scenarios) <= n_samples:
        return scenarios
    return random.sample(scenarios, n_samples)


class ModelInferenceEngine:
    """Handle model loading and inference for action generation."""

    def __init__(
        self,
        model_path: str,
        parser_mode: str,
        quantization: str = "none",
        device: str = "auto",
    ):
        self.model_path = model_path
        self.quantization = quantization
        self.device = device
        self.parser_mode = parser_mode
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _get_quantization_config(self):
        """Get quantization config based on selection."""
        if self.quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.quantization == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        return None

    def _load_model(self):
        """Load the model and tokenizer."""
        print(f"Loading model from: {self.model_path}")
        print(f"Using quantization: {self.quantization}")

        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )

            # Get quantization config
            quantization_config = self._get_quantization_config()

            # Load model
            model_kwargs = {
                "trust_remote_code": True,
            }

            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
            else:
                model_kwargs["torch_dtype"] = (
                    torch.float16 if torch.cuda.is_available() else torch.float32
                )
                model_kwargs["device_map"] = (
                    self.device if self.device != "auto" else "auto"
                )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **model_kwargs
            )

            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            print(f"Model loaded successfully on device: {self.model.device}")

        except Exception as e:
            print(f"Error loading model: {e}")
            raise RuntimeError(f"Failed to load model from {self.model_path}: {e}")

    def generate_action(
        self,
        emitter_scenario: str,
        instruction: str,
        num_beam_groups: int,
        diversity_penalty: float,
        maximum_per_sampled: int,
    ) -> tuple[List[List[any]], int]:
        """Generate a single action from emitter scenario."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Model failed to load. Cannot generate actions without a working model."
            )

        try:
            # Set num_beams = num_beam_groups for maximum diversity
            num_beams = num_beam_groups

            # Format prompt
            prompt = self._format_prompt(emitter_scenario, instruction)

            # Tokenize input
            inputs = self.tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            # Generate response using diverse beam search
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=400,
                    num_beams=num_beams,
                    num_beam_groups=num_beam_groups,
                    diversity_penalty=diversity_penalty,
                    num_return_sequences=num_beams,
                    do_sample=False,  # Disable sampling when using beam search
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    stop_strings=["]"],  # Stop generation when JSON array ends
                    tokenizer=self.tokenizer,  # Required for stop_strings
                )

            # Decode all responses and collect valid ones
            all_actions = []
            failed_count = 0

            for output in outputs:
                generated_text = self.tokenizer.decode(output, skip_special_tokens=True)

                # Find the assistant's response after the chat template
                response = generated_text.split("assistant\n")[-1].strip()

                # Parse actions from response using FormattedResponse
                try:
                    actions = self._parse_action_from_response(response)
                    all_actions.append(actions)
                except ValueError as e:
                    failed_count += 1
                    # Skip invalid outputs
                    continue

            # Return up to maximum_per_sampled valid actions and failed count
            return all_actions[:maximum_per_sampled], failed_count

        except Exception as e:
            print(f"Error during generation: {e}")
            raise RuntimeError(f"Failed to generate action: {e}")

    def _format_prompt(self, emitter_scenario: str, instruction: str) -> str:
        """Format the prompt using chat template."""
        user_prompt = emitter_scenario

        # Use chat template
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_prompt},
        ]

        # Apply the tokenizer's chat template
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        return prompt

    def _parse_action_from_response(self, response: str) -> List[any]:
        """Parse action sequence using individual action validation based on parser_mode."""
        try:
            # Parse JSON array format
            sequence_data = json.loads(response)

            # Validate each action individually using modality-specific action classes
            if self.parser_mode == "eye":
                validated_actions = [
                    EyeAction.model_validate(action) for action in sequence_data
                ]
            elif self.parser_mode == "arm":
                validated_actions = [
                    ArmAction.model_validate(action) for action in sequence_data
                ]
            elif self.parser_mode == "lightbar":
                validated_actions = [
                    LightbarAction.model_validate(action) for action in sequence_data
                ]
            else:
                raise ValueError(f"Unknown parser_mode: {self.parser_mode}")

            return validated_actions

        except (json.JSONDecodeError, Exception) as e:
            print(f"Action validation failed for response: {response[:100]}...")
            print(f"Error: {e}")
            raise ValueError(
                f"Could not parse action from response: {response[:200]}..."
            )


def generate_actions_for_scenarios(
    scenarios: List[Dict[str, Any]],
    model_engine: ModelInferenceEngine,
    instruction: str,
    output_file: Path,
    test_name: str,
    num_beam_groups: int,
    diversity_penalty: float,
    maximum_per_sampled: int,
    max_retries: int = 3,
) -> None:
    """Generate actions for all scenarios and save results."""

    # Create output directory
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results = []
    total_beams_generated = 0
    total_failed_parses = 0

    print(f"Generating actions for {len(scenarios)} scenarios...")

    with open(output_file, "w", encoding="utf-8") as f:
        # Add progress bar for scenarios
        with tqdm(total=len(scenarios), desc="Processing scenarios") as pbar:
            for scenario in scenarios:
                scenario_id = scenario["id"]
                emitter_scenario = scenario["emitter_scenario"]

                pbar.set_description(f"Processing scenario {scenario_id}")

                success = False
                retries = 0

                while not success and retries < max_retries:
                    try:
                        all_action_sequences, failed_parses = (
                            model_engine.generate_action(
                                emitter_scenario,
                                instruction,
                                num_beam_groups,
                                diversity_penalty,
                                maximum_per_sampled,
                            )
                        )

                        # Track parsing statistics
                        total_beams_generated += num_beam_groups  # We generated 8 beams
                        total_failed_parses += failed_parses  # How many failed to parse

                        # Check if we got any valid outputs
                        if len(all_action_sequences) == 0:
                            raise ValueError("No valid action sequences generated")

                        # Create result entries for each valid output
                        for i, action_sequence in enumerate(all_action_sequences, 1):
                            result = scenario.copy()
                            result["actions"] = [
                                action.model_dump() for action in action_sequence
                            ]
                            result["id"] = f"{scenario_id}_t{i}"

                            # Write immediately
                            results.append(result)
                            f.write(json.dumps(result, ensure_ascii=False) + "\n")
                            f.flush()

                        success = True

                    except (ValueError, RuntimeError) as e:
                        retries += 1
                        print(
                            f"Generation failed for scenario {scenario_id}, retry {retries}/{max_retries}: {e}"
                        )
                        if retries >= max_retries:
                            print(
                                f"Failed to generate valid action for scenario {scenario_id} after {max_retries} retries"
                            )

                pbar.update(1)

    print(f"Generated {len(results)} successful generations")
    print(f"Total parsing failures: {total_failed_parses}")
    print(f"Results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate actions for DPO training")
    parser.add_argument(
        "--scenarios_file",
        type=Path,
        required=True,
        help="Path to scenarios JSONL file",
    )
    parser.add_argument(
        "--training_log_file",
        type=Path,
        required=True,
        help="Path to training log CSV file with valid IDs",
    )
    parser.add_argument(
        "--instruction_file",
        type=Path,
        required=True,
        help="Path to instruction text file",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to the model for generation",
    )
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Output directory path"
    )
    parser.add_argument(
        "--test_name", type=str, required=True, help="Test name for output file naming"
    )
    parser.add_argument(
        "--test_phase",
        action="store_true",
        help="Enable test phase (samples 10 random scenarios)",
    )
    parser.add_argument(
        "--quantization",
        choices=["none", "4bit", "8bit"],
        default="none",
        help="Model quantization method",
    )
    parser.add_argument(
        "--num_beam_groups",
        type=int,
        default=4,
        help="Number of beam groups for diverse beam search (num_beams will equal this)",
    )
    parser.add_argument(
        "--diversity_penalty",
        type=float,
        default=1.0,
        help="Diversity penalty for diverse beam search",
    )
    parser.add_argument(
        "--maximum_per_sampled",
        type=int,
        default=4,
        help="Maximum number of valid outputs to keep per scenario",
    )
    parser.add_argument(
        "--sampling_ratio",
        type=float,
        default=0.2,
        help="Ratio of scenarios to sample for DPO training (default: 0.2)",
    )
    parser.add_argument(
        "--parser_mode",
        choices=["eye", "arm", "lightbar"],
        required=True,
        help="Parser mode: 'eye' for eye actions, 'arm' for arm actions, 'lightbar' for lightbar actions",
    )

    args = parser.parse_args()

    # Validate input files exist
    if not args.scenarios_file.exists():
        print(f"Error: Scenarios file not found: {args.scenarios_file}")
        return 1
    if not args.training_log_file.exists():
        print(f"Error: Training log file not found: {args.training_log_file}")
        return 1
    if not args.instruction_file.exists():
        print(f"Error: Instruction file not found: {args.instruction_file}")
        return 1

    # Load instruction
    print(f"Loading instruction from: {args.instruction_file}")
    instruction = load_instruction_prompt(args.instruction_file)

    # Load metrics from training log
    print(f"Loading training metrics from: {args.training_log_file}")
    metrics = load_training_log_with_metrics(args.training_log_file)
    print(f"Found {len(metrics)} scenarios with metrics")

    # Load and filter scenarios
    print(f"Loading scenarios from: {args.scenarios_file}")
    scenarios = load_jsonl_file(args.scenarios_file)
    print(f"Loaded {len(scenarios)} total scenarios")

    filtered_scenarios = filter_scenarios_by_metrics(scenarios, metrics)
    print(f"Filtered to {len(filtered_scenarios)} scenarios with metrics")

    # Sample scenarios based on importance or test phase
    if args.test_phase:
        sampled_scenarios = sample_scenarios(filtered_scenarios, 10)
        print(f"Test phase: Sampled {len(sampled_scenarios)} scenarios for testing")
    else:
        sampled_scenarios = importance_based_sampling(
            filtered_scenarios, metrics, args.sampling_ratio
        )
        print(
            f"Production: Sampled {len(sampled_scenarios)} scenarios using importance sampling"
        )

        # Plot sampling distribution
        plot_sampling_distribution(
            sampled_scenarios, metrics, args.output_dir, args.test_name
        )

    # Setup output file path
    output_file = args.output_dir / args.test_name / f"actions_{args.test_name}.jsonl"

    # Initialize model engine
    model_engine = ModelInferenceEngine(
        args.model_name_or_path, args.parser_mode, args.quantization
    )

    # Generate actions
    generate_actions_for_scenarios(
        sampled_scenarios,
        model_engine,
        instruction,
        output_file,
        args.test_name,
        args.num_beam_groups,
        args.diversity_penalty,
        args.maximum_per_sampled,
    )

    return 0


if __name__ == "__main__":
    exit(main())
