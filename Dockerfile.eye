FROM ubuntu:22.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Set display for headless operation
ENV DISPLAY=:99

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    xz-utils \
    python3 \
    python3-pip \
    libgl1-mesa-glx \
    libglu1-mesa \
    libxi6 \
    libxrender1 \
    libxrandr2 \
    libxss1 \
    libxcursor1 \
    libxcomposite1 \
    libasound2 \
    libpulse0 \
    xvfb \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libwayland-client0 \
    libwayland-cursor0 \
    libwayland-egl1 \
    libegl1-mesa \
    libxkbfile1 \
    libxkbcommon-dev \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /app

# Download and install Blender 4.5.0
RUN wget -q https://download.blender.org/release/Blender4.5/blender-4.5.0-linux-x64.tar.xz \
    && tar -xf blender-4.5.0-linux-x64.tar.xz \
    && mv blender-4.5.0-linux-x64 /opt/blender \
    && rm blender-4.5.0-linux-x64.tar.xz

# Add Blender to PATH
ENV PATH="/opt/blender:$PATH"

# Install Python packages
RUN pip3 install \
    tqdm \
    json5

# Copy the eye_motion.py script
COPY src/animation_gen/eye_motion.py /app/eye_motion.py

# Copy the Blender model files and background texture
COPY blender/scene_eyes_av.blend /app/scene_eyes_av.blend
COPY blender/scene_eyes_robot.blend /app/scene_eyes_robot.blend
COPY blender/autumn_field_puresky_4k.exr /app/autumn_field_puresky_4k.exr

# Create output directory
RUN mkdir -p /app/output

# Set up Xvfb for headless operation
COPY docker_entrypoint.sh /app/docker_entrypoint.sh
RUN chmod +x /app/docker_entrypoint.sh

# Set the entrypoint
ENTRYPOINT ["/app/docker_entrypoint.sh"]