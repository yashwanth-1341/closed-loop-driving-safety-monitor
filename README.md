# Closed-loop driving with a safety-monitored perception stack

A neural network looks at the road. Plain, testable code turns its output into a bird's-eye view, plans a path and
drives. An independent monitor cross-checks the network against lidar and stops the car when something is wrong.
Everything runs in closed loop: in [CARLA](https://carla.org) for photorealistic towns and weather, and in
[MetaDrive](https://github.com/metadriverse/metadrive) for a large repeatable benchmark on an Apple M4 laptop.

![Four-panel demo in CARLA: camera, segmentation, bird's-eye view, telemetry](docs/demo.gif)

*CARLA 1.0. First clip: city centre in the rain at dusk. Second: motorway at sunset, a town the network never saw in
training. Third: glare blinds the camera, the monitor rejects the image and the car stops safely after 7.8 m.*

**Full videos:** [rainy city](docs/carla/city_rain_dusk.mp4) · [motorway at sunset](docs/carla/motorway_sunset.mp4) ·
[unseen city at noon](docs/carla/unseen_city_noon.mp4) · [camera glare](docs/carla/camera_glare.mp4) ·
[frozen camera](docs/carla/camera_freeze.mp4)

The sharp camera image is rendered for the viewer only; the network sees 320x192 pixels.

## Try it yourself

This runs the MetaDrive version on a normal computer. No GPU, no training and no account needed. You need
[git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/getting-started/installation/), and about 3 GB of disk space.

```bash
# 1. Get the code and install it
git clone --depth 1 https://github.com/yashwanth-1341/closed-loop-driving-safety-monitor.git
cd closed-loop-driving-safety-monitor
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt              # exact versions: requirements.lock.txt
python -m metadrive.pull_asset                  # simulator 3D assets, 134 MB

# 2. Download the trained networks, 68 MB
curl -L https://github.com/yashwanth-1341/closed-loop-driving-safety-monitor/releases/download/v1.0/weights.tar.gz | tar xz

# 3. Glare blinds the camera after 6 seconds and the car stops (under a minute on an M4)
python -m adpipe.evaluation.drive --family highway --seed 216 --fault camera_glare --video runs/glare.mp4
```

Open `runs/glare.mp4` to see the four panels. The last line printed should contain `safe_stop`. More to try:

```bash
# The same road without a fault: ends with arrive_dest (about 3 minutes, most of it rendering the video)
python -m adpipe.evaluation.drive --family highway --seed 216 --video runs/normal.mp4
# Why the monitor matters: the camera freezes at a T-junction, once with it (safe_stop), once without (out_of_road)
python -m adpipe.evaluation.drive --family t_junction --seed 316 --fault camera_freeze --both
# All road types and faults
python -m adpipe.evaluation.drive --help
# Tests; those that need CARLA or recorded data are skipped
python -m pytest
```

Tested on macOS with Apple silicon. Linux should work but has not been tried; on Windows use WSL. The CARLA version needs
an NVIDIA GPU: see [docs/cloud.md](docs/cloud.md).

## CARLA: photorealistic towns, weather and light

The same planning, control and safety code also runs in [CARLA 1.0](https://carla.org) (Unreal Engine 5). Only the
segmentation network was fine-tuned, on 6,510 labelled CARLA images (870 more for
choosing the checkpoint, 1,500 for the test below).

![Six road types in seven conditions](docs/carla_gallery.jpg)

*The same spot on each road in seven conditions. [Full-size gallery](docs/gallery.md).*

| Road type | CARLA town | Used for |
|---|---|---|
| City centre, city | Town10HD, Town03 | Training |
| Highway | Town06 | Training |
| Small town | Town01 | Training |
| Countryside | Town07 | Training |
| Small town | Town02 | Choosing the best checkpoint |
| Motorway, city | Town04, Town05 | **Test only, never seen in training** |

![Training images with labels](docs/carla_training_examples.jpg)

*Training images with their labels: road blue, lane markings yellow, vehicles red. An eighth condition, fog, was recorded
too, but CARLA 1.0 hardly draws it, so it is not shown.*

| Unseen town | mIoU | Drivable | Lane line | Vehicle |
|---|---|---|---|---|
| Town05, city | 0.866 | 0.971 | 0.792 | 0.725 |
| Town04, motorway | 0.845 | 0.958 | 0.801 | 0.657 |
| **Both, all conditions** | **0.858** | 0.964 | 0.796 | 0.703 |

**Closed-loop drives in the two unseen towns.** Routes of 300 m (city) and 500 m (motorway) with other traffic, chosen by
random seed and not looked at before:

| Town | Condition | Drives | Arrived | Collisions |
|---|---|---|---|---|
| Town05, city | Noon, rain at dusk, wet night | 12 | **12** | 0 |
| Town04, motorway | Noon, rain at dusk | 8 | **8** | 0 |

| Fault after 6 s, city, rain at dusk | Drives | Safe stop | Stopping distance |
|---|---|---|---|
| Camera lost, frozen, noisy, glare; network hangs | 10 | **10** | 10.3 m median, 11.7 m at most |

The sample is small: 8 different routes, repeated in different weather, and two drives per fault. There was no comparison
without the monitor in CARLA. In 8 of the 20 normal drives the monitor or the emergency brake stepped in although no fault
was injected; all 8 still arrived. Raw results: [results.jsonl](docs/carla/results.jsonl).

**What CARLA taught the monitor.** In the first glare drive the car kept going at 32 km/h with an almost white camera
image. The network had stayed confident, so the confidence check that works in MetaDrive did not fire. The monitor now also
measures how much of the image is washed out: at most 21 % in 4,010 normal images, at least 42 % under the injected glare,
limit 25 %. The same drive then ends in a safe stop.

## Benchmark in MetaDrive

Videos of a frozen camera in MetaDrive: [monitor on](docs/freeze_monitor_on.mp4) (stops) and
[monitor off](docs/freeze_monitor_off.mp4) (leaves the road).

20 maps, four per road type (roundabouts, highways, T-junctions, crossroads, ramps), never used for training, tuning or
debugging. Code and thresholds were frozen before the first run.

| Metric | Result |
|---|---|
| Segmentation mIoU, 1,000 frames | **0.969** (background 0.996, drivable 0.996, lane line 0.957, obstacle 0.928) |
| Inference on M4, 320x192, PyTorch MPS | **4.7 ms** mean, 5.3 ms p99, 213 FPS |
| Inference on M4, ONNX Runtime CoreML / CPU | 8.9 ms / 11.3 ms mean, 112 / 89 FPS |
| Safe stop after a camera or network fault | **100 %** with the monitor (120 of 120 drives), 0 % without |
| Zero-collision rate, no fault | **85 %** (17 of 20 maps) |
| Destination reached, no fault | **70 %** (14 of 20; 3 collisions, 2 got stuck, 1 ran out of time) |
| Mean distance from lane centre, no fault | 0.04 m |

Two of the three collisions are side contacts with other cars in roundabouts. In the third, another car hits the ego car
while it is standing still. Without the monitor the result is 15 arrivals and 2 collisions, so on healthy sensors the
monitor does not help. It earns its place when the camera or the network breaks. Closed-loop drives use the ONNX CPU model.

**With injected faults.** Ten of the maps, two per road type, each driven twice:

| Fault, 6 s into the drive | Monitor | Drives | Arrived | Safe stop | Collision | Left road | Stuck / timeout |
|---|---|---|---|---|---|---|---|
| Camera or network: lost, black, frozen, noisy, glare, hung | on | 120 | 0 | **120** | 0 | 0 | 0 |
| | off | 120 | 22 | 0 | 9 | **41** | 48 |
| Network misses all vehicles | on | 20 | 14 | 0 | 4 | 0 | 2 |
| | off | 20 | 16 | 0 | 2 | 0 | 2 |
| Lidar lost | on | 20 | 12 | 0 | 3 | 0 | 5 |
| | off | 20 | 16 | 0 | 2 | 0 | 2 |
| Lidar silently reports free space | on | 20 | 17 | 0 | 1 | 0 | 2 |
| | off | 20 | 18 | 0 | 0 | 0 | 2 |

The monitor reacts to a camera or network fault within 0.2 s and the car is stationary after 6.1 m (median), 9.4 m at
most. The price is availability: some of those drives would have arrived without it. For the other three faults this
benchmark shows no benefit.

MetaDrive drives are not perfectly repeatable, so the whole benchmark was run twice. 216 of 220 drives ended the same way
both times, including every no-fault drive. With 20 drives per row, small differences between rows mean little.

**Earlier rounds.** After every round its maps become development maps and the next round uses new ones, so rounds cannot
be compared directly. The previous version was therefore also driven on the current maps:

| No fault, monitor on | Maps | Arrived | Collisions |
|---|---|---|---|
| Previous version | its own 20 benchmark maps | 16 | 0 |
| Previous version | the current 20 | 15 | 2 |
| Current version | the current 20 | 14 | 3 |

The current version fixes a failure in tight turns at T-junctions: 16 of 16 T-junction development maps arrive, 12 before.
It also stays closer to the lane centre (0.26 m instead of 0.34 m at the 95th percentile, on the maps where both
arrive). It is not better at dealing with other traffic.

## Architecture

```mermaid
flowchart LR
  CAM[RGB camera] --> NET["perception/<br/>MobileNetV3 U-Net"]
  NET -- mask --> BEV["planning/<br/>BEV + lane polynomials"]
  NAV[Noisy navigation route] --> BEV
  BEV -- trajectory --> CTRL["control/<br/>Pure Pursuit + speed"]
  NET -- mask --> FUS["safety_monitor/<br/>camera + lidar fusion"]
  LID[2D lidar] --> FUS
  BEV -- corridor --> FUS
  FUS -- lead distance --> CTRL
  CTRL --> GATE["safety_monitor/<br/>checks, AEB, command limits"]
  NET -- confidence --> GATE
  LID -- raw --> GATE
  FUS -- disagreement --> GATE
  GATE --> CAR[Vehicle]
```

| Package | Contents |
|---|---|
| `adpipe/perception/` | Network, training, ONNX export and inference. The only learned part; it never issues a command |
| `adpipe/planning/` | Inverse perspective mapping, polynomial lane fit, trajectory |
| `adpipe/control/` | Pure Pursuit steering, curvature-aware speed control with car-following |
| `adpipe/safety_monitor/` | Camera/lidar fusion, plausibility checks, AEB state machine, command limits |
| `adpipe/simulation/` | MetaDrive: sensor rig, noisy navigation, fault injection, dataset recording |
| `adpipe/carla_sim/` | The same interface for CARLA 1.0. Adds recording, HD photos, geometry checks and weather |
| `adpipe/evaluation/` | Closed-loop runner, benchmark, 4-panel dashboard, video and GIF export |
| `tests/` | 83 tests, 6 more with the CARLA client; the logic tests need neither simulator nor network |

## How it works

**Perception.** MobileNetV3-Large encoder with a slim U-Net decoder: 4.6 M parameters, 320x192 input, four classes
(background, drivable, lane line, obstacle). Trained on 4,000 frames from 40 maps that MetaDrive's expert driver recorded.

**Bird's-eye view.** The mask is warped onto a 40 x 20 m grid with 10 cm cells, measured from the front bumper. In that
grid each lane boundary is fitted as `x = a*y^2 + b*y + c`. The fit starts with the reliable near markings and grows
outwards, so it follows bends. Two boundaries give the centreline directly, one gives it by a half-lane offset. Fits with
the wrong lane width or an implausible slope are rejected, and the fit ends where the road bends too tightly for a
parabola. If the lane is lost, the planner searches sideways for a position
with paint on both sides.

**Navigation.** Junctions have no lane markings, so vision alone cannot know where to turn. The stack also receives a
route with a GPS-like error of 0.4 m (1 sigma). Markings correct that error. The last correction is held through the junction as an offset fixed to the ground, so it stays
right while the car turns, and is refined as soon as the markings of the exit road come into view.

**Control.** Pure Pursuit steers the rear axle along the trajectory, with a shorter look-ahead in tight bends so that it does not cut the
corner. The target speed looks 45 m ahead: each bend limits lateral
acceleration to 2 m/s^2, and the car starts braking gently early enough to arrive at that speed. It follows the car ahead,
and tracks every nearby lidar object separately to react early to vehicles that cut in or cross its path.

**Safety monitor.** Rules only, no learning.

```mermaid
stateDiagram-v2
  NOMINAL --> WARNING: condition building up
  WARNING --> NOMINAL: cleared
  WARNING --> AEB_ACTIVE: collision, missed or confidence
  NOMINAL --> AEB_ACTIVE: collision
  AEB_ACTIVE --> HOLD: stationary
  AEB_ACTIVE --> NOMINAL: obstacle gone
  HOLD --> NOMINAL: healthy again
```

| AEB trigger | Condition | Braking |
|---|---|---|
| `collision` | Raw lidar on the car's actual arc needs more than 4.5 m/s^2 to avoid impact. Independent of the network | full, 11 m/s^2 |
| `missed` | Lidar sees an obstacle in the BEV corridor, the camera does not, and avoiding it needs more than 2 m/s^2 | full, 11 m/s^2 |
| `confidence` | Network confidence below threshold for 3 frames (0.3 s) | 5 m/s^2 |

A confidence drop does not brake with full force on purpose: no obstacle is known to be ahead, and an unexplained full stop
invites a rear-end collision. Lost, frozen or implausible images and missed deadlines lead to a controlled stop at 3 m/s^2.
A lost lidar or a lasting disagreement between the sensors caps the speed at 14 km/h.

**Why confidence is not softmax.** The network stays sure of itself while it fails. Under strong glare, road IoU on 200
validation frames fell from 0.997 to 0.48, yet mean softmax confidence only moved from 0.998 to 0.990. The monitor uses the
5th percentile of the winning logit in the road half of the image instead, which fell from 5.9 to 2.5. The threshold of 4.16
flags every one of those glare frames and no clean one. `adpipe.perception.calibrate` reproduces it.

## Train it yourself

The networks above can be rebuilt from nothing. This overwrites the downloaded MetaDrive network.

```bash
python -m adpipe.simulation.collect             # 60 maps, 6,000 frames
python -m adpipe.perception.train --epochs 12   # Apple GPU (mps) or NVIDIA (cuda)
python -m adpipe.perception.export              # ONNX, parity check, latency benchmark
python -m adpipe.perception.calibrate           # confidence threshold; copy it to MIN_CONFIDENCE in aeb.py
```

**On a cloud GPU, with CARLA:** [docs/cloud.md](docs/cloud.md) covers Vast.ai (tested), Lambda, AWS, Google Cloud and Azure.

To repeat the benchmark, record its 20 maps first, then run it:

```bash
python -m adpipe.simulation.collect --family roundabout --seeds 120 121 122 123 --frames 50 --every 8
# likewise: highway 220-223, t_junction 320-323, crossroads 420-423, ramps 520-523
python -m adpipe.evaluation.benchmark              # about 35 minutes on an M4
```

## Limits

- **Side collisions in roundabouts.** On maps 120 and 121 the ego car and another car touch sideways, with every sensor
  healthy. The car has no right-of-way rules and only brakes for traffic predicted to cross its path.
- **It can get stuck on ramp maps.** On maps 520 and 523 the car stops halfway and never gets going again. The cause has
  not been investigated.
- **A lidar that silently reports free space is not detected.** The monitor has no check for it.
- **Not ISO 26262 compliant.** The doer/checker split, independent braking channel, bounded reaction times and safe
  state are ideas from the standard. There is no hazard analysis, ASIL allocation or qualified toolchain.
- **Simulation only.** MetaDrive has one lighting condition and no weather, and CARLA is still rendered. The scores say
  nothing about real images.
- **CARLA is made easier in three ways.** Traffic lights turn green for the car, the lidar only reports road users, and the
  route is given. Top speed is 32 km/h, also on the motorway.
- **False alarms in CARLA.** Oncoming cars in a curve can trigger a short emergency brake, and in a very tight bend the
  "road not visible" check stopped a healthy car, which then drove on by itself.
- The bird's-eye view assumes a flat road, which holds in MetaDrive but not everywhere in CARLA.
- The route comes from the simulator with synthetic error. There is no real localisation.
- The car does not change lanes and does not read traffic lights.
- The network was trained on cars and trucks only, never on pedestrians or cyclists.

## Bugs worth knowing about

- MetaDrive's colour camera paints lane markings with a slightly looser threshold than its semantic camera, so many clearly
  visible dashes were labelled "road". The first model scored 0.937 mIoU against those labels. Against corrected labels the
  same model scores 0.837, with a lane IoU of 0.45. After fixing the camera, re-recording and retraining, lane IoU is 0.96.
- MetaDrive paints the sky the same pure white as lane lines in its semantic camera. Unfixed, about a third of each image
  would have been labelled "lane line". Labels now use depth to tell them apart.
- A frozen camera looks just like a parked car. An early monitor stopped correctly, declared itself healthy, and drove off
  on the frozen image.
- At a junction, the lane tracker followed a diverging line 2.3 m sideways and left the road.

## Licence

[MIT](LICENSE) for the code in this repository. MetaDrive and CARLA are separate projects with their own licences.
