#!/bin/bash

# Start Xvfb for headless operation
Xvfb :99 -screen 0 1024x768x24 > /dev/null 2>&1 &

# Wait for Xvfb to start
sleep 2

# Execute the passed command
exec "$@"