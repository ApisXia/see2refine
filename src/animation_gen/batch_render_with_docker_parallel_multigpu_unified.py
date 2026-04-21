import json
import os
import time
import logging
import subprocess
import argparse
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


def transform_action_format(actions):
    """Transform actions from dict format to list of lists format"""
    action_list = []
    for action in actions:
        action_list.append([action["angle"], action["distance"], action["speed"]])
    return action_list


def setup_logging(log_file):
    """Setup detailed logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def format_time(seconds):
    """Format seconds to readable time format"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}m {secs:.0f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{int(hours)}h {int(minutes)}m"


def get_available_gpus():
    """Get list of available GPU IDs"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            gpu_ids = [
                int(line.strip())
                for line in result.stdout.strip().split("\n")
                if line.strip()
            ]
            return gpu_ids
        return []
    except Exception:
        return []


def check_gpu_support():
    """Check if GPU support is available and return available GPU count"""
    # First check if nvidia-smi is available on host
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            print("No NVIDIA GPU detected on host system")
            return False, []
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        print("nvidia-smi not found - no NVIDIA GPU available")
        return False, []

    # Check if Docker has GPU runtime support
    try:
        result = subprocess.run(
            ["docker", "info"], capture_output=True, text=True, timeout=10
        )
        if "nvidia" not in result.stdout.lower():
            print("Docker does not have NVIDIA runtime configured")
            print("To enable GPU support, install nvidia-docker2:")
            print("  sudo apt-get update")
            print("  sudo apt-get install nvidia-docker2")
            print("  sudo systemctl restart docker")
            return False, []
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        print("Could not check Docker configuration")
        return False, []

    # Get available GPUs
    gpu_ids = get_available_gpus()
    if not gpu_ids:
        print("No GPUs detected")
        return False, []

    # Try a simple GPU test with a minimal container
    try:
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--gpus",
                "all",
                "alpine:latest",
                "echo",
                "GPU test",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            print(
                f"Docker GPU support confirmed - {len(gpu_ids)} GPUs available: {gpu_ids}"
            )
            return True, gpu_ids
        else:
            print(f"Docker GPU test failed: {result.stderr}")
            return False, []
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ) as e:
        print(f"Docker GPU test error: {e}")
        return False, []


def get_mode_config(mode):
    """Get configuration based on animation mode"""
    if mode == "arm":
        return {
            "motion_class": "ArmMotion",
            "motion_module": "arm_motion",
            "dockerfile_cpu": "Dockerfile.arm",
            "dockerfile_gpu": "Dockerfile.arm.gpu",
            "image_name_cpu": "blender-renderer-arm-cpu",
            "image_name_gpu": "blender-renderer-arm-gpu",
            "blend_files": {
                "self-driving car": "/app/scene_arm_av.blend",
                "delivery robot": "/app/scene_arm_robot.blend",
            },
            "model_names": {
                "self-driving car": "Car_with_Arm",
                "delivery robot": "Robot_with_Arm",
            },
            "default_workers": 4,
        }
    elif mode == "eye":
        return {
            "motion_class": "EyeMotion",
            "motion_module": "eye_motion",
            "dockerfile_cpu": "Dockerfile.eye",
            "dockerfile_gpu": "Dockerfile.eye.gpu",
            "image_name_cpu": "blender-renderer-cpu",
            "image_name_gpu": "blender-renderer-gpu",
            "blend_files": {
                "self-driving car": "/app/scene_eyes_av.blend",
                "delivery robot": "/app/scene_eyes_robot.blend",
            },
            "model_names": {
                "self-driving car": "Car_with_Eye",
                "delivery robot": "Robot_with_Eye",
            },
            "default_workers": 4,
        }
    elif mode == "lightbar":
        return {
            "motion_class": "LightBarMotion",
            "motion_module": "lightbar_motion",
            "dockerfile_cpu": "Dockerfile.lightbar",
            "dockerfile_gpu": "Dockerfile.lightbar.gpu",
            "image_name_cpu": "blender-renderer-lightbar-cpu",
            "image_name_gpu": "blender-renderer-lightbar-gpu",
            "blend_files": {
                "self-driving car": "/app/scene_lightbar_av.blend",
                "delivery robot": "/app/scene_lightbar_robot.blend",
            },
            "model_names": {
                "self-driving car": "Car_with_LightBar",
                "delivery robot": "Robot_with_LightBar",
            },
            "default_workers": 4,
        }
    else:
        raise ValueError(
            f"Unknown mode: {mode}. Supported modes: 'arm', 'eye', 'lightbar'"
        )


def build_docker_images(mode_config):
    """Build both CPU and GPU Docker images"""
    success_cpu = False
    success_gpu = False

    # Build CPU image
    try:
        print("Building CPU Docker image...")
        subprocess.run(
            [
                "docker",
                "build",
                "-f",
                mode_config["dockerfile_cpu"],
                "-t",
                mode_config["image_name_cpu"],
                ".",
            ],
            check=True,
            cwd=".",
        )
        print("CPU Docker image built successfully!")
        success_cpu = True
    except subprocess.CalledProcessError as e:
        print(f"Failed to build CPU Docker image: {e}")

    # Build GPU image if GPU support is available
    gpu_available, gpu_ids = check_gpu_support()
    if gpu_available:
        try:
            print("Building GPU Docker image...")
            subprocess.run(
                [
                    "docker",
                    "build",
                    "-f",
                    mode_config["dockerfile_gpu"],
                    "-t",
                    mode_config["image_name_gpu"],
                    ".",
                ],
                check=True,
                cwd=".",
            )
            print("GPU Docker image built successfully!")
            success_gpu = True
        except subprocess.CalledProcessError as e:
            print(f"Failed to build GPU Docker image: {e}")
            print("Falling back to CPU rendering...")
    else:
        print("GPU support not available, building CPU image only...")

    return success_cpu, success_gpu, gpu_ids


def render_animation_with_docker(
    action_list,
    output_filename,
    output_dir,
    emitter,
    direction,
    safety_implications,
    mode_config,
    skip_rendering=False,
    use_gpu=True,
    gpu_id=0,
):
    """Render a single animation using Docker with specific GPU or CPU"""
    if skip_rendering:
        return True, "SKIPPED"

    # Get absolute paths
    abs_output_dir = os.path.abspath(output_dir)

    # Select Blender scene based on emitter
    if "self-driving car" in emitter:
        blend_file = mode_config["blend_files"]["self-driving car"]
        model_name = mode_config["model_names"]["self-driving car"]
    elif "delivery robot" in emitter:
        blend_file = mode_config["blend_files"]["delivery robot"]
        model_name = mode_config["model_names"]["delivery robot"]
    else:
        raise ValueError(f"Unknown emitter type: {emitter}")

    # Create temporary script for this animation
    script_content = f"""
import sys
import logging

# Set Blender logging level to suppress verbose output BEFORE importing bpy
logging.getLogger("bpy").setLevel(logging.ERROR)

sys.path.append('/app')
from {mode_config["motion_module"]} import {mode_config["motion_class"]}

# Initialize Motion
motion = {mode_config["motion_class"]}('{blend_file}', '{model_name}')

# Generate animation
action_list = {action_list}
output_path = '/app/output/{output_filename}'
direction = {repr(direction)}
safety_implications = {repr(safety_implications)}

motion.generate_animation(
    action_list=action_list,
    saving_path=output_path,
    direction=direction,
    safety_level=safety_implications,
    start_frame=0,
    extra_frame=12,
    skip_render=False
)

# Cleanup
motion.cleanup()
print(f"Animation rendered successfully: {output_filename}")
"""

    # Write script to temporary file in a simple location
    script_filename = f"temp_script_{output_filename.replace('.mp4', '.py')}"
    script_path = os.path.join(abs_output_dir, script_filename)
    with open(script_path, "w") as f:
        f.write(script_content)

    try:
        # Use GPU container if available, otherwise fail
        if use_gpu:
            docker_cmd = [
                "docker",
                "run",
                "--rm",
                "--gpus",
                f"device={gpu_id}",
                "-v",
                f"{abs_output_dir}:/app/output",
                "-v",
                f"{script_path}:/app/render_script.py",
                mode_config["image_name_gpu"],
                "blender",
                "--background",
                "--python",
                "/app/render_script.py",
                "--threads",
                "1",
                "--enable-autoexec",
            ]
            rendering_type = f"GPU{gpu_id}"
        else:
            docker_cmd = [
                "docker",
                "run",
                "--rm",
                "--memory",
                "4g",
                "--pids-limit",
                "50",
                "-v",
                f"{abs_output_dir}:/app/output",
                "-v",
                f"{script_path}:/app/render_script.py",
                mode_config["image_name_cpu"],
                "blender",
                "--background",
                "--python",
                "/app/render_script.py",
                "--threads",
                "1",
                "--enable-autoexec",
            ]
            rendering_type = "CPU"

        result = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=1200,
            env=dict(os.environ, BLENDER_USER_CONFIG="/tmp"),
        )

        if result.returncode == 0:
            # Verify the output file was actually created
            output_file_path = os.path.join(abs_output_dir, output_filename)
            if os.path.exists(output_file_path):
                os.remove(script_path)
                return True, rendering_type
            else:
                print(
                    f"Warning: Docker completed but output file not found: {output_filename}"
                )
                print(f"Docker stdout: {result.stdout[-500:]}")  # Last 500 chars
                print(f"Docker stderr: {result.stderr[-500:]}")  # Last 500 chars
                return False, rendering_type
        else:
            print(f"Docker rendering failed for {output_filename}")
            print(f"Return code: {result.returncode}")
            print(f"Docker stdout: {result.stdout[-500:]}")  # Last 500 chars
            print(f"Docker stderr: {result.stderr[-500:]}")  # Last 500 chars
            return False, rendering_type

    except subprocess.TimeoutExpired:
        return False, rendering_type
    except Exception:
        return False, rendering_type
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


def process_animation_task(args):
    """Process a single animation task - used for parallel processing"""
    (
        line_num,
        data,
        output_dir,
        keyword,
        skip_existing,
        skip_rendering,
        gpu_available,
        gpu_id,
        logger,
        mode_config,
    ) = args

    try:
        animation_start_time = time.time()

        # Extract required fields from JSONL
        actions = data["actions"]
        emitter = data["emitter"]
        direction = data["direction"]
        safety_implications = data["safety_implications"]
        data_id = data["id"]

        # Validate required fields
        if not actions:
            return {
                "success": False,
                "line_num": line_num,
                "error": "No actions found",
                "animation_time": 0,
                "rendering_type": "SKIPPED",
            }

        if not emitter or not direction or not safety_implications:
            return {
                "success": False,
                "line_num": line_num,
                "error": f"Missing required fields: emitter={bool(emitter)}, direction={bool(direction)}, safety_implications={bool(safety_implications)}",
                "animation_time": 0,
                "rendering_type": "SKIPPED",
            }

        action_list = actions  # Use original format

        # Generate output filename using keyword_id format
        output_filename = f"{keyword}_{data_id}.mp4"
        output_path = os.path.join(output_dir, output_filename)

        # Check if file already exists
        if skip_existing and os.path.exists(output_path):
            return {
                "success": True,
                "line_num": line_num,
                "filename": output_filename,
                "skipped": True,
                "animation_time": 0,
                "rendering_type": "SKIPPED",
            }

        # Log processing start (thread-safe)
        logger.info(
            f"Processing line {line_num}: {output_filename} (Actions: {len(action_list)} steps) on GPU{gpu_id if gpu_available else 'CPU'}"
        )

        # Render animation using Docker
        success, rendering_type = render_animation_with_docker(
            action_list,
            output_filename,
            output_dir,
            emitter,
            direction,
            safety_implications,
            mode_config,
            skip_rendering,
            use_gpu=gpu_available,
            gpu_id=gpu_id,
        )

        animation_time = time.time() - animation_start_time

        if success:
            logger.info(
                f"Completed: {output_filename} using {rendering_type} (took {format_time(animation_time)})"
            )
            return {
                "success": True,
                "line_num": line_num,
                "filename": output_filename,
                "skipped": False,
                "animation_time": animation_time,
                "rendering_type": rendering_type,
            }
        else:
            raise Exception("Docker rendering failed")

    except Exception as e:
        return {
            "success": False,
            "line_num": line_num,
            "error": str(e),
            "data": data,
            "animation_time": (
                time.time() - animation_start_time
                if "animation_start_time" in locals()
                else 0
            ),
            "rendering_type": "ERROR",
        }


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Batch render animations with Docker using multiple GPUs"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["arm", "eye", "lightbar"],
        help="Animation mode: 'arm' for arm animations, 'eye' for eye animations, 'lightbar' for lightbar animations",
    )
    parser.add_argument(
        "--keyword", type=str, required=True, help="Keyword for output filename prefix"
    )
    parser.add_argument(
        "--data-file",
        type=str,
        required=True,
        help="Path to input JSONL file",
    )
    parser.add_argument(
        "--output-dir", type=str, default="batch_render_docker", help="Output directory"
    )
    parser.add_argument(
        "--skip-rendering",
        action="store_true",
        default=False,
        help="Skip rendering (for testing)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", default=True, help="Skip existing files"
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=4,
        help="Number of workers per GPU (default: 4)",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated GPU IDs to use (e.g., '0,1,2' or 'all')",
    )

    args = parser.parse_args()

    # Get mode configuration
    mode_config = get_mode_config(args.mode)

    # Configuration
    mode = args.mode
    keyword = args.keyword
    data_file = args.data_file
    output_dir = args.output_dir
    skip_rendering = args.skip_rendering
    skip_existing = args.skip_existing
    workers_per_gpu = args.workers_per_gpu or mode_config["default_workers"]
    gpu_ids_arg = args.gpu_ids

    error_log_file = os.path.join(output_dir, "error_log.txt")
    process_log_file = os.path.join(output_dir, "process_log.txt")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Setup logging
    logger = setup_logging(process_log_file)

    # Build Docker images and get available GPUs
    success_cpu, success_gpu, all_gpu_ids = build_docker_images(mode_config)
    if not success_cpu:
        logger.error("Failed to build CPU Docker image. Exiting.")
        return

    # Process GPU IDs argument
    if gpu_ids_arg is None or gpu_ids_arg.lower() == "all":
        gpu_ids = all_gpu_ids  # Use all available GPUs
    else:
        try:
            requested_gpu_ids = [int(x.strip()) for x in gpu_ids_arg.split(",")]
            # Validate that requested GPUs are available
            invalid_gpus = [
                gpu_id for gpu_id in requested_gpu_ids if gpu_id not in all_gpu_ids
            ]
            if invalid_gpus:
                logger.error(
                    f"Requested GPU IDs {invalid_gpus} are not available. Available GPUs: {all_gpu_ids}"
                )
                return
            gpu_ids = requested_gpu_ids
        except ValueError:
            logger.error(
                f"Invalid GPU IDs format: {gpu_ids_arg}. Use comma-separated integers like '0,1,2'"
            )
            return

    gpu_available = success_gpu and len(gpu_ids) > 0

    if gpu_available:
        max_workers = len(gpu_ids) * workers_per_gpu
        logger.info(
            f"GPU Docker support available: {len(gpu_ids)} GPUs detected: {gpu_ids}"
        )
        logger.info(
            f"Using {workers_per_gpu} workers per GPU, total {max_workers} workers"
        )
    else:
        max_workers = 4  # Fallback to CPU with 4 workers
        logger.info("No GPU support available, falling back to CPU rendering")

    # Initialize tracking
    errors = []
    successful_renders = 0
    skipped_existing = 0
    start_time = time.time()

    logger.info("=" * 60)
    logger.info(f"DOCKER MULTI-GPU PARALLEL BATCH {mode.upper()} RENDERING STARTED")
    logger.info(f"Mode: {mode}")
    logger.info(f"Data file: {data_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Skip rendering: {skip_rendering}")
    logger.info(f"Skip existing files: {skip_existing}")
    logger.info(f"Parallel workers: {max_workers}")
    if gpu_available:
        logger.info(f"GPUs: {gpu_ids}")
        logger.info(f"Workers per GPU: {workers_per_gpu}")
    logger.info("=" * 60)

    # Read all tasks from JSONL file
    tasks = []

    with open(data_file, "r") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())

                # Assign GPU ID based on task index if GPU available
                if gpu_available:
                    task_index = len(tasks)
                    gpu_id = gpu_ids[task_index % len(gpu_ids)]
                else:
                    gpu_id = 0

                tasks.append(
                    (
                        line_num,
                        data,
                        output_dir,
                        keyword,
                        skip_existing,
                        skip_rendering,
                        gpu_available,
                        gpu_id,
                        logger,
                        mode_config,
                    )
                )
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing error on line {line_num}: {e}")
                errors.append(
                    {
                        "line": line_num,
                        "id": "unknown",
                        "error_type": "JSONDecodeError",
                        "error_message": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                )

    total_lines = len(tasks)
    logger.info(f"Total animations to process: {total_lines}")

    # Setup progress bar
    progress_bar = tqdm(
        total=total_lines,
        desc=f"Processing {mode} animations",
        unit="animation",
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    animation_times = []
    completed_count = 0

    # Process tasks in parallel with GPU distribution
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(process_animation_task, task): task for task in tasks
        }

        # Process completed tasks
        for future in as_completed(future_to_task):
            result = future.result()
            completed_count += 1

            if result["success"]:
                if result["skipped"]:
                    skipped_existing += 1
                    progress_bar.set_description(f"Skipped {result['filename']}")
                else:
                    successful_renders += 1
                    animation_times.append(result["animation_time"])

                    # Calculate ETA
                    if len(animation_times) > 0:
                        avg_time = sum(animation_times) / len(animation_times)
                        remaining_animations = total_lines - completed_count
                        eta = (
                            avg_time * remaining_animations / max_workers
                        )  # Adjust ETA for parallel processing
                        progress_bar.set_description(
                            f"Completed {result['filename']} using {result['rendering_type']} "
                            f"(avg: {format_time(avg_time)}, ETA: {format_time(eta)})"
                        )
            else:
                # Handle errors
                errors.append(
                    {
                        "line": result["line_num"],
                        "id": (result["data"]["id"] if "data" in result else "unknown"),
                        "error_type": "ProcessingError",
                        "error_message": result["error"],
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                logger.error(
                    f"Error processing line {result['line_num']}: {result['error']}"
                )

            progress_bar.update(1)

    # Close progress bar
    progress_bar.close()

    # Calculate final statistics
    total_time = time.time() - start_time
    failed_renders = len(errors)
    processed_files = successful_renders + failed_renders

    logger.info("=" * 60)
    logger.info(f"DOCKER MULTI-GPU PARALLEL BATCH {mode.upper()} RENDERING COMPLETED")
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Total files: {total_lines}")
    logger.info(f"Successful renders: {successful_renders}")
    logger.info(f"Failed renders: {failed_renders}")
    logger.info(f"Skipped existing: {skipped_existing}")
    logger.info(f"Parallel workers: {max_workers}")
    if gpu_available:
        logger.info(f"GPUs used: {gpu_ids}")
        logger.info(f"Workers per GPU: {workers_per_gpu}")
    logger.info(
        f"Success rate: {(successful_renders/max(1, processed_files))*100:.1f}%"
    )
    if successful_renders > 0:
        avg_time = sum(animation_times) / len(animation_times) if animation_times else 0
        logger.info(f"Average time per animation: {avg_time:.2f}s")
        sequential_time = avg_time * successful_renders
        speedup = sequential_time / total_time if total_time > 0 else 1
        logger.info(f"Parallel speedup: {speedup:.2f}x")
    logger.info("=" * 60)

    # Save error log
    if errors:
        with open(error_log_file, "w") as f:
            f.write(
                f"Error Log for Docker Multi-GPU Batch {mode.capitalize()} Rendering\n"
            )
            f.write("=" * 60 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total errors: {len(errors)}\n")
            f.write("=" * 60 + "\n\n")
            for error in errors:
                f.write(f"Line: {error['line']}\n")
                f.write(f"ID: {error['id']}\n")
                f.write(f"Error Type: {error['error_type']}\n")
                f.write(f"Error Message: {error['error_message']}\n")
                f.write(f"Timestamp: {error['timestamp']}\n")
                f.write("-" * 60 + "\n")
        logger.info(f"Error log saved to: {error_log_file}")
    else:
        logger.info("No errors encountered!")

    logger.info(
        f"Docker multi-GPU parallel batch {mode} rendering process completed successfully!"
    )

    # Comprehensive Docker cleanup
    logger.info("Cleaning up Docker containers and processes...")
    try:
        # Stop all running containers (safer command)
        result = subprocess.run(
            ["docker", "ps", "-q"],
            capture_output=True,
            text=True,
        )
        if result.stdout.strip():
            container_ids = result.stdout.strip().split("\n")
            for container_id in container_ids:
                subprocess.run(
                    ["docker", "stop", container_id],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            logger.info(f"Stopped {len(container_ids)} running containers")
        else:
            logger.info("No running containers to stop")

        # Kill any remaining Blender processes
        subprocess.run(
            ["pkill", "-f", "blender"],
            capture_output=True,
            text=True,
        )
        logger.info("Cleaned up any remaining Blender processes")

    except Exception as e:
        logger.warning(f"Container cleanup warning: {e}")


if __name__ == "__main__":
    main()
