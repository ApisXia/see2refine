#!/usr/bin/env python3
"""
Filter scenes data to include only directions 9, 10, 11, 12, 1, 2, 3 o'clock
and save to front_see_scenes.jsonl
"""

import json
import os


def filter_front_scenes():
    # Define the target directions
    target_directions = {
        "9 o'clock",
        "10 o'clock",
        "11 o'clock",
        "12 o'clock",
        "1 o'clock",
        "2 o'clock",
        "3 o'clock",
    }

    input_file = "out/synthesized_scenes/selected_scenes/basic_scenes.jsonl"
    output_file = "out/synthesized_scenes/selected_scenes/front_see_scenes.jsonl"

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    filtered_count = 0
    total_count = 0

    with open(input_file, "r", encoding="utf-8") as infile, open(
        output_file, "w", encoding="utf-8"
    ) as outfile:

        for line in infile:
            total_count += 1

            # Parse JSON line
            data = json.loads(line.strip())

            # Check if direction is in target set
            if data["direction"] in target_directions:
                filtered_count += 1
                # Write filtered data to output file
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write("\n")

    print(f"Filtered {filtered_count} scenes out of {total_count} total scenes")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    filter_front_scenes()
