# Running it on a cloud GPU

There are two parts, with very different needs:

| Part | What it needs | Where it runs |
|---|---|---|
| **MetaDrive**: benchmark, fault injection, 4-panel video | Python 3.11, no GPU required | A laptop, or any cloud machine |
| **CARLA 1.0**: photorealistic towns, weather, fine-tuning | NVIDIA RTX GPU, Docker, Ubuntu 22.04 | A rented GPU **virtual machine** |

If you only want to see the stack drive, start with MetaDrive and the [README](../README.md#try-it-yourself). The rest of this page
is about CARLA.

## What the machine must have

| | Needed | Comment |
|---|---|---|
| GPU | NVIDIA RTX class with 24 GB (RTX 4090, A10, A10G, L4) | About 17 GB were in use while recording. CARLA renders with Vulkan, so pure compute cards are a poor choice |
| Driver | 550 or newer | `cloud/setup.sh` checks it |
| Disk | 150 GB or more | The script stops below 100 GB free. The downloads alone are 21 GB |
| System | Ubuntu 22.04, x86-64, root access, Docker | |
| Type | A real virtual machine | The script starts Docker itself, so container-only offers do not work |

## Which platform

Only Vast.ai has been tested. The others meet the requirements on paper, according to their documentation.

| Platform | Choose | Notes | Status |
|---|---|---|---|
| [Vast.ai](https://docs.vast.ai) | Template "Ubuntu 22.04 VM", RTX 4090 | Pick a VM, not a Docker template. A stopped instance still pays for its disk, so destroy it | **Tested** |
| [Lambda](https://docs.lambda.ai/public-cloud/on-demand/creating-managing-instances/) | 1x A10, Lambda Stack image (Ubuntu 22.04) | The image includes the NVIDIA container toolkit. Log in as `ubuntu` | Untested |
| [AWS EC2](https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html) | `g5.2xlarge` (A10G) or `g6.2xlarge` (L4), Deep Learning Base GPU AMI for Ubuntu 22.04 | Raise the root volume to 150 GB. New accounts often have a GPU quota of 0 and must request an increase first | Untested |
| [Google Cloud](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-g-series) | `g2-standard-8` (L4), Ubuntu 22.04, "NVIDIA RTX Virtual Workstation" switched on | Install the [RTX workstation driver](https://docs.cloud.google.com/compute/docs/gpus/install-grid-drivers) and Docker first | Untested |
| [Azure](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/n-series-driver-setup) | `Standard_NV36ads_A10_v5` (full A10), Ubuntu 22.04 | Needs Microsoft's GRID driver, with Secure Boot and vTPM off. Install Docker first | Untested |
| [RunPod Pods](https://docs.runpod.io/pods/overview) | | **Does not work for CARLA with these scripts:** Pods cannot start Docker containers. | Not supported |

## Steps, the same on every platform

1. Start the machine with your SSH key and log in. The scripts need root, so on AWS, Google Cloud, Azure and Lambda run
   `sudo -i` first.
2. If `docker info` fails, install Docker: `curl -fsSL https://get.docker.com | sh`
3. Get the code and set everything up. The script tests the driver, disk, Docker and Vulkan **before** the 21 GB download,
   so an unsuitable machine is found while it has cost next to nothing.

   ```bash
   git clone https://github.com/yashwanth-1341/closed-loop-driving-safety-monitor.git
   cd closed-loop-driving-safety-monitor
   cloud/setup.sh
   ```

4. **Shortcut:** to only watch it drive, download the trained networks and go straight to the videos.

   ```bash
   curl -L https://github.com/yashwanth-1341/closed-loop-driving-safety-monitor/releases/download/v1.0/weights.tar.gz | tar xz
   cloud/run.sh videos-small
   ```

   To rebuild everything instead, work through the steps. Recording skips scenes that are already complete, so it can be restarted.

   ```bash
   cloud/run.sh check           # sensors, geometry and vehicle against the real simulator
   cloud/run.sh collect-small   # labelled images: 8 towns, up to 8 weather and light conditions
   cloud/run.sh train           # train, export to ONNX, calibrate the monitor
   cloud/run.sh photos          # HD photos of every road type in every condition
   cloud/run.sh videos-small    # closed-loop drives with the 4-panel video
   ```

   The training step fine-tunes the MetaDrive network if `runs/seg/best.pt` exists (it is part of the download above). Otherwise it starts from ImageNet weights.

5. Copy the results to your own computer:

   ```bash
   rsync -av -e "ssh -p PORT" USER@HOST:PATH/closed-loop-driving-safety-monitor/runs/ runs/
   ```

6. **Delete the machine.** On most platforms a stopped machine still costs money for its disk. Check that the list of
   instances is empty.

Long steps should survive a lost connection: run them inside `tmux`.

## If something goes wrong

| Message | Meaning |
|---|---|
| `NOT USABLE: driver older than 550` | Choose another host or image, or install a newer driver |
| `NOT USABLE: Vulkan does not see the GPU` | The driver has no graphics support. Use the workstation driver (Google Cloud, Azure) or another host |
| `NOT USABLE: Docker does not run here` | You are inside a container, or Docker is not installed (step 2) |
| `CARLA did not start` | The last 40 log lines are printed above. `cloud/server.sh` restarts the server |

CARLA's ports (2000 to 2002) have no password. Do not open them in the platform's firewall; everything runs on the machine
itself and only SSH is needed.
