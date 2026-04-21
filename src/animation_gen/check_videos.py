#!/usr/bin/env python3
import os
import cv2
import argparse
from pathlib import Path


def check_video_playable(video_path):
    """Check if a video file is playable and fully rendered."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, "Cannot open video file"

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or frame_count <= 0:
            cap.release()
            return (
                False,
                f"Invalid video properties (fps: {fps}, frames: {frame_count})",
            )

        # Try to read a few frames to verify content
        frames_checked = 0
        max_frames_to_check = min(10, frame_count)

        for _ in range(max_frames_to_check):
            ret, frame = cap.read()
            if not ret:
                cap.release()
                return False, f"Cannot read frame {frames_checked + 1}"
            frames_checked += 1

        # Try to seek to the end to check if video is complete
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        ret, frame = cap.read()

        cap.release()

        if not ret:
            return False, "Cannot read final frame (video may be incomplete)"

        return True, f"OK (fps: {fps:.1f}, frames: {frame_count})"

    except Exception as e:
        return False, f"Error: {str(e)}"


def main(folder_path):
    folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"Error: Folder '{folder_path}' does not exist")
        return

    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    video_files = []

    for ext in video_extensions:
        video_files.extend(folder_path.glob(f"*{ext}"))
        video_files.extend(folder_path.glob(f"**/*{ext}"))

    if not video_files:
        print(f"No video files found in '{folder_path}'")
        return

    print(f"Checking {len(video_files)} video files in '{folder_path}'...")
    print("=" * 60)

    problematic_videos = []

    for video_file in sorted(video_files):
        is_ok, message = check_video_playable(video_file)
        relative_path = video_file.relative_to(folder_path)

        if is_ok:
            print(f"✓ {relative_path}: {message}")
        else:
            print(f"✗ {relative_path}: {message}")
            problematic_videos.append(video_file)

    print("=" * 60)
    print(
        f"Summary: {len(video_files) - len(problematic_videos)} OK, {len(problematic_videos)} problematic"
    )

    if problematic_videos:
        # Remove duplicates
        unique_videos = list(set(problematic_videos))

        print(f"\nProblematic videos ({len(unique_videos)} unique):")
        for i, video in enumerate(unique_videos, 1):
            print(f"{i}. {video.relative_to(folder_path)}")

        print(
            f"\nDo you want to remove these problematic videos? Type 'yes' to confirm: ",
            end="",
        )
        response = input().strip().lower()

        if response == "yes":
            removed_count = 0
            for video in unique_videos:
                try:
                    os.remove(video)
                    print(f"Removed: {video.relative_to(folder_path)}")
                    removed_count += 1
                except Exception as e:
                    print(f"Error removing {video.relative_to(folder_path)}: {e}")
            print(
                f"\nRemoved {removed_count} out of {len(unique_videos)} problematic videos."
            )
        else:
            print("No files were removed.")

    else:
        print("\nAll videos are OK!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check video files for playability")
    parser.add_argument(
        "--path",
        required=True,
        help="Path to folder containing video files (default: out/dpo_exp/eye_basic_small/round1/rendered/)",
    )

    args = parser.parse_args()
    main(args.path)
