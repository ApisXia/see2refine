# Docker-based Batch Rendering Setup

Blender 4.5 rendering runs inside Docker containers, one per eHMI modality. Supports CPU and GPU with automatic fallback.

## Prerequisites

- Docker installed on your system
- For GPU support: NVIDIA Docker runtime (`nvidia-docker2`)

## Enable GPU Support

```bash
# Ubuntu/Debian
sudo apt-get install nvidia-docker2
sudo systemctl restart docker
```

The rendering script auto-detects available GPUs and falls back to CPU if none are found.

## Build the Images

There are six Dockerfiles — one CPU and one GPU variant per modality:

| Modality | CPU | GPU |
| --- | --- | --- |
| Eyes | `Dockerfile.eye` | `Dockerfile.eye.gpu` |
| Arm | `Dockerfile.arm` | `Dockerfile.arm.gpu` |
| Lightbar | `Dockerfile.lightbar` | `Dockerfile.lightbar.gpu` |

```bash
# Eyes
docker build -f Dockerfile.eye -t blender-eye-cpu .
docker build -f Dockerfile.eye.gpu -t blender-eye-gpu .

# Arm
docker build -f Dockerfile.arm -t blender-arm-cpu .
docker build -f Dockerfile.arm.gpu -t blender-arm-gpu .

# Lightbar
docker build -f Dockerfile.lightbar -t blender-lightbar-cpu .
docker build -f Dockerfile.lightbar.gpu -t blender-lightbar-gpu .
```
