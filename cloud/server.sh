#!/usr/bin/env bash
# (Re)start the CARLA server without a display and wait until it answers.
set -euo pipefail
cd "$(dirname "$0")/.."
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --name carla --runtime=nvidia --net=host -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD/server:/workspace" carla-runtime bash CarlaUnreal.sh -RenderOffScreen -nosound >/dev/null
for _ in $(seq 60); do
  .venv/bin/python -c "import carla; c = carla.Client('localhost', 2000); c.set_timeout(5); c.get_server_version()" \
    2>/dev/null && { echo "CARLA is up"; exit 0; }
  sleep 5
done
docker logs --tail 40 carla; echo "CARLA did not start"; exit 1
