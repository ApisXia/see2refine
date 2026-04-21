#!/usr/bin/env python3
"""
Common utility functions for SFT data processing.
"""

import json
from pathlib import Path
from typing import List, Dict, Any


def load_jsonl_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Load data from a JSONL file.

    Args:
        file_path: Path to the JSONL file

    Returns:
        List of dictionaries loaded from the file

    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                data.append(entry)
            except Exception as e:
                print(f"Warning: Skipping line {line_num} in {file_path}: {e}")
    return data


def load_actions_by_id(action_file: Path) -> Dict[int, Dict[str, Any]]:
    """
    Load action data from JSONL file, indexed by ID.

    Args:
        action_file: Path to the action JSONL file

    Returns:
        Dictionary mapping ID to action entry
    """
    actions = {}
    data = load_jsonl_file(action_file)

    for entry in data:
        if "id" in entry:
            actions[entry["id"]] = entry
        else:
            print(f"Warning: Entry missing ID field in {action_file}")

    return actions


def load_instruction_prompt(instruction_file: Path) -> str:
    """
    Load the instruction prompt from a text file.

    Args:
        instruction_file: Path to the instruction file

    Returns:
        The instruction text as a string

    Raises:
        FileNotFoundError: If the instruction file doesn't exist
        Exception: If there's an error reading the file
    """
    try:
        with open(instruction_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        raise FileNotFoundError(f"Instruction file not found: {instruction_file}")
    except Exception as e:
        raise Exception(f"Error reading instruction file: {e}")


def write_json_file(
    data: List[Dict[str, Any]], file_path: Path, indent: int = 2
) -> None:
    """
    Write data to a JSON file.

    Args:
        data: List of dictionaries to write
        file_path: Path to the output JSON file
        indent: Indentation level for pretty printing
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), indent=indent)
    print(f"Wrote {len(data)} entries to {file_path}")
