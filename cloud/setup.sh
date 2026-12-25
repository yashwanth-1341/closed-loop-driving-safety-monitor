#!/usr/bin/env bash
# Run once as root on a fresh Ubuntu 22.04 GPU machine with Docker. Platforms: docs/cloud.md.
# Tested on a Vast.ai "Ubuntu 22.04 VM" with an RTX 4090 and 200 GB of disk.
# Every step can be repeated. Stops with a clear message as soon as the machine turns out to be unsuitable.
set -euo pipefail
cd "$(dirname "$0")/.."
PACK=AdditionalMaps_1.0.tar.gz
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nNOT USABLE: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run this as root (sudo -i)"
say "machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "no NVIDIA driver"
[ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)" -ge 550 ] || die "driver older than 550"
[ "$(df --output=avail -BG . | tail -1 | tr -dc 0-9)" -ge 100 ] || die "less than 100 GB of free disk"
docker info >/dev/null 2>&1 || die "Docker does not run here"

if ! command -v nvidia-container-runtime >/dev/null; then
  say "NVIDIA container toolkit (Vast.ai's VM image configures it but does not install it)"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y nvidia-container-toolkit >/dev/null
  nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
fi

say "Vulkan inside a container (cheap test before the large download)"
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all ubuntu:22.04 bash -c \
  'apt-get -qq update >/dev/null && apt-get -qq install -y vulkan-tools libgl1 libglx0 libegl1 libxext6 >/dev/null 2>&1; vulkaninfo --summary' \
  | grep -i "deviceName.*nvidia" || die "Vulkan does not see the GPU; rent another host"

say "CARLA, extra towns (21 GB together) and Python packages, in parallel"
fetch() { [ -f "$1.ok" ] || { curl -fsSL --retry 5 -C - -o "$1" "https://downloads.carlasim.com/Linux/$1" && touch "$1.ok"; }; }
fetch CARLA_1.0.tar.gz & p1=$!
fetch $PACK & p2=$!
( command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  [ -d .venv ] || uv venv -q -p 3.12 .venv
  uv pip install -q -p .venv torch torchvision segmentation-models-pytorch opencv-python-headless numpy onnx onnxruntime \
     onnxscript imageio imageio-ffmpeg pytest carla==1.0 ) & p3=$!
wait $p1; wait $p2; wait $p3

say "unpacking and adding the extra towns"
if [ ! -f server.ok ]; then
  rm -rf server && mkdir server && tar xzf CARLA_1.0.tar.gz -C server --strip-components=1
  tool=$(find server -name carla_pack.py | head -1)
  [ -n "$tool" ] || { curl -fsSLo carla_pack.py https://raw.githubusercontent.com/carla-simulator/carla/1.0/Util/ContentPacks/carla_pack.py; tool=carla_pack.py; }
  python3 "$tool" install $PACK --server server
  chown -R 1000:1000 server 2>/dev/null || sudo chown -R 1000:1000 server  # Unreal refuses to run as root
  touch server.ok
fi
# Same system packages as CARLA's own image (Util/Docker/Release.Dockerfile), without copying 20 GB into it.
docker build -q -t carla-runtime - <<'D'
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y libsdl2-2.0 xserver-xorg libvulkan1 libomp5 \
    xdg-user-dirs && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 carla
WORKDIR /workspace
USER carla
D
cloud/server.sh
.venv/bin/python - <<'P'
import carla
c = carla.Client("localhost", 2000); c.set_timeout(300)
print("server", c.get_server_version()); print(sorted(m.split("/")[-1] for m in c.get_available_maps()))
P
