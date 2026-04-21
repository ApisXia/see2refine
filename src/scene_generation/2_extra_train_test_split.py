import argparse
import json
import os
from pathlib import Path
import random


def load_jsonl(file_path):
    """Load JSONL file and return list of IDs from entries."""
    ids = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                ids.append(entry["id"])
    return ids


def split_train_test(ids, train_ratio=0.8, seed=42):
    """Split IDs into train and test sets."""
    random.seed(seed)
    shuffled_ids = ids.copy()
    random.shuffle(shuffled_ids)

    split_point = int(len(shuffled_ids) * train_ratio)
    train_ids = shuffled_ids[:split_point]
    test_ids = shuffled_ids[split_point:]

    return sorted(train_ids), sorted(test_ids)


def save_split_indices(train_ids, test_ids, output_path):
    """Save train/test IDs to output file."""
    split_data = {
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "split_ratio": f"{len(train_ids)}:{len(test_ids)}",
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Split JSONL file into train/test sets (4:1 ratio)"
    )
    parser.add_argument(
        "--input_file",
        required=True,
        help="Input JSONL file path",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="Train ratio (default: 0.8 for 4:1 split)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible splits"
    )

    args = parser.parse_args()

    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file {args.input_file} not found!")
        return

    # Load entries and get IDs
    print(f"Loading entries from {args.input_file}...")
    ids = load_jsonl(args.input_file)
    print(f"Found {len(ids)} entries")

    # Split into train/test
    print(f"Splitting with ratio {args.train_ratio}...")
    train_ids, test_ids = split_train_test(ids, args.train_ratio, args.seed)

    # Generate output path (same base folder)
    input_path = Path(args.input_file)
    output_filename = f"{input_path.stem}_train_test_split.json"
    output_path = input_path.parent / output_filename

    # Save split IDs
    save_split_indices(train_ids, test_ids, output_path)

    print(f"Split completed:")
    print(f"  Train IDs: {len(train_ids)} entries")
    print(f"  Test IDs: {len(test_ids)} entries")
    print(f"  Split saved to: {output_path}")


if __name__ == "__main__":
    main()
