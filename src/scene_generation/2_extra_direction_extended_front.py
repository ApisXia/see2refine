#!/usr/bin/env python3
"""
Filter scenes data to include only directions 1-4 o'clock and 8-12 o'clock
with optional random downsampling
"""

import json
import os
import random
import argparse


def filter_direction_scenes(input_file, output_file, downsample_size=None, seed=42):
    """
    Filter scenes by direction and optionally downsample.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        downsample_size: If specified, randomly sample this many scenes
        seed: Random seed for reproducibility
    """
    # Define the target directions (1-4 o'clock and 8-12 o'clock)
    target_directions = {
        "1 o'clock",
        "2 o'clock",
        "3 o'clock",
        "4 o'clock",
        "8 o'clock",
        "9 o'clock",
        "10 o'clock",
        "11 o'clock",
        "12 o'clock",
    }

    # Set random seed for reproducibility
    random.seed(seed)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    filtered_scenes = []
    total_count = 0

    # Read and filter scenes
    with open(input_file, "r", encoding="utf-8") as infile:
        for line in infile:
            total_count += 1
            data = json.loads(line.strip())

            # Check if direction is in target set
            if data["direction"] in target_directions:
                filtered_scenes.append(data)

    filtered_count = len(filtered_scenes)
    print(f"Filtered {filtered_count} scenes out of {total_count} total scenes")

    # Apply downsampling if requested
    if downsample_size is not None:
        if downsample_size < filtered_count:
            filtered_scenes = random.sample(filtered_scenes, downsample_size)
            print(f"Downsampled to {downsample_size} scenes")
        else:
            print(
                f"Downsample size ({downsample_size}) >= filtered count ({filtered_count}), keeping all"
            )

    # Write output
    with open(output_file, "w", encoding="utf-8") as outfile:
        for data in filtered_scenes:
            json.dump(data, outfile, ensure_ascii=False)
            outfile.write("\n")

    print(f"Output saved to: {output_file}")
    print(f"Final scene count: {len(filtered_scenes)}")


def main():
    parser = argparse.ArgumentParser(
        description="Filter scenes by direction (1-4, 8-12 o'clock) with optional downsampling"
    )
    parser.add_argument(
        "--input",
        "-i",
        default="out/synthesized_scenes/selected_scenes/basic_scenes.jsonl",
        help="Input JSONL file path",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="out/synthesized_scenes/selected_scenes/direction_extended_front_scenes.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--downsample",
        "-d",
        type=int,
        default=None,
        help="Downsample to this many scenes (optional)",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    args = parser.parse_args()

    filter_direction_scenes(args.input, args.output, args.downsample, args.seed)


if __name__ == "__main__":
    main()
