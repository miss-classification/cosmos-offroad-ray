<div align="center">

# Every Season on Every Trail

**Real drives. New weather. New places.**

Video generation for physical AI with Ray and NVIDIA Cosmos Transfer 2.5

[**Interactive replay**](https://paint-the-trail.pages.dev/replay/) · [Getting started](#getting-started) · [RC car study](#rc-car-study-same-drive-9-new-places)

<img src="docs/media/hero.gif" width="720" alt="One real 5.8 s drive followed by Cosmos Transfer 2.5 outputs for golden hour, night rain, autumn, blue hour, blizzard and rain">

</div>

| **288 / 288** | **51.5 min** | **6.98x** | **100.9 s** |
|:---:|:---:|:---:|:---:|
| clips succeeded on the first attempt | full run on 8 A100s | generation speedup, 8 GPUs vs 1 | 8 drives in the live Ray Serve app |

## Keep the drive, change the world

| | Trail study | RC car study |
|---|---|---|
| **Goal** | New weather, light and season | A new place |
| **Source video** | ATV footage from the public TartanDrive 2.0 dataset | One office drive, Anyscale Robotics Lab |
| **Control signal** | Edge map of every frame | Depth map of every frame |
| **Model** | Cosmos Transfer 2.5, distilled edge, 4 steps | Cosmos Transfer 2.5, depth, 35 steps |
| **Hardware** | 8 nodes with 1 A100 each | 1 node with 4 H100s |
| **Time per clip** | 80 s for 93 frames | About 5 min for 93 frames |
| **Code** | [`src/offroad_ray/`](src/offroad_ray), [`jobs/`](jobs), [`configs/`](configs) | [`rc_car/`](rc_car) |

The two studies use different models and GPUs, so their timings are not comparable.

> The animations on this page are compressed to fit GitHub's size limits. The [interactive replay](https://paint-the-trail.pages.dev/replay/) shows the trail results at full resolution.

## Trail study: new weather on demand

Off-road perception models need night rain, snow and smoke, and those conditions are scarce in recorded data.
This pipeline takes real clips from [TartanDrive 2.0](https://theairlab.org/TartanDrive2) (CMU AirLab, CC BY 4.0),
computes a Canny edge map for every frame, and asks [Cosmos Transfer 2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
to generate a new video that follows those edges under a text prompt. The edges keep the geometry; the prompt sets
light, weather, season and surface.

<p align="center">
  <img src="docs/media/four_worlds.gif" width="720" alt="Golden hour, night rain, autumn and blizzard from the same recording and edge map">
  <br><sub>Golden hour, night rain, autumn and blizzard, generated from the same recording and edge map.</sub>
</p>

<p align="center">
  <img src="docs/media/before_after_night_rain.gif" width="720" alt="Source clip on the left, night rain output on the right">
  <br><sub>Source on the left, generated night rain on the right.</sub>
</p>

<p align="center">
  <img src="docs/media/nine_drives_night_rain.gif" width="720" alt="The night rain prompt applied to nine different drives">
  <br><sub>The same night rain prompt on nine drives. Headlight falloff and wet ground follow each trail's layout.</sub>
</p>

### Ray: the engine behind every frame

<p align="center"><img src="docs/media/architecture.svg" width="100%" alt="Architecture: Ray Data clip preparation, clip catalog, ray.wait scheduler, eight persistent CosmosActor GPU workers, validated outputs and Ray Data scoring; Ray Serve PaintAPI and multiplexed Painter replicas reuse the same actor class"></p>

| Stage | Ray component | Responsibility |
|---|---|---|
| Clip prep | **Ray Data** | Decode, resample 10 Hz to 16 fps, encode, verify, precompute lossless edge controls on worker CPUs |
| Generation | **Ray Core actors** | One persistent actor per GPU owns a long-lived Cosmos child process (own torch/CUDA stack); the 2B model loads once |
| Scheduling | **`ray.wait`** | One request in flight per actor, infra retries on a replacement actor, per-request records for resume |
| Scoring | **Ray Data** | Edge F1 vs source, CIELAB chroma, frozen-frame checks, blind Cosmos-Reason1 judge |
| Interactive application | **Ray Serve** | Same actors behind FastAPI; `@serve.multiplexed` routes a scene to the replica that already cached its latents |

<p align="center">
  <img src="docs/media/serve_app.gif" width="720" alt="Screen recording of the Ray Serve application generating 8 drives on 8 GPUs">
  <br><sub>Interactive Ray Serve application: a drive and condition are selected, then 8 drives are generated in parallel on 8 GPUs (playback accelerated).</sub>
</p>

### 288 new clips in under an hour

| Actors (1x A100 each) | Wall time | Generation speedup | Median per request |
|---:|---:|---:|---:|
| 1 | 2067.75 s | 1.00x | 79.79 s |
| 2 | 1107.90 s | 1.96x | 80.19 s |
| 4 | 624.94 s | 3.75x | 80.26 s |
| 8 | 398.39 s | 6.98x | 80.27 s |

Denoising (4 steps, distilled edge model) is 79% of each 80 s request, so throughput scales with the number of GPUs.
All reported results use the Cosmos guardrails (text and video). Full numbers:
[`results/report/index.html`](results/report/index.html).

## RC car study: same drive, 9 new places

The Anyscale Robotics Lab converted a Traxxas Sledge, a 1/8-scale RC car, into a research platform. This study takes a
6.2-second segment of a drive through the office and generates the same drive in nine new places.

<p align="center">
  <img src="docs/media/rc_original_and_depth.gif" width="840" alt="The original office drive on the left and its depth map on the right">
  <br><sub>Input: the original office drive, and the depth map that guides every generated video.</sub>
</p>

<p align="center">
  <img src="docs/media/rc_nine_places.gif" width="840" alt="The same drive as a warehouse, supermarket, factory, hospital, data center, construction site, parking garage, greenhouse and forest trail">
  <br><sub>Output: 9 generated places, in sync with the original. All nine share the same depth map, model settings and random seed.</sub>
</p>

1. **Prepare.** Convert the recording to 1280x720 at 15 fps.
2. **Estimate depth.** Video Depth Anything computes one depth map per frame from the color video.
3. **Describe each place.** Each prompt gives the shapes in the office a new identity: a desk becomes a medical cart, open booths become patient bays.
4. **Generate in parallel.** One Ray worker per GPU loads the model once, then takes places from a shared queue.

**Control strength** sets the influence of the depth map. We compared three values across all nine places:

| Strength | Result |
|---|---|
| 0.4 | Most realistic, but the video no longer follows the recorded drive |
| **0.6 (selected)** | Clearly the new place, and close to the recorded drive |
| 0.8 | Office furniture begins to reappear |

These are early results from one drive, judged from still frames, with no formal human review yet. Commands and settings: [`rc_car/README.md`](rc_car/README.md).

### Depth control on H100: about 3x faster than A100

| GPU | Clips measured | Time per 93-frame clip | Relative speed |
|---|---|---|---|
| NVIDIA A100 80 GB | 1 | 868 s | 1.0x |
| NVIDIA H100 80 GB | 28 | 292 s (median) | About 3x |

Both use the depth model with 35 steps at 720p on one GPU. The H100 clips ranged from 289 to 322 s. Treat the ratio as indicative: the A100 figure
comes from a single clip of a different video, and that run also computed its depth map.
Not measured yet: the distilled edge model on H100, multi-GPU scaling on H100, and any B200 performance.

<details>
<summary><b>RC car hardware and wiring</b></summary>
<br>

| Part | Component |
|---|---|
| Compute | NVIDIA Jetson AGX Thor |
| Cameras | 3 Intel RealSense D435i |
| Control | Arduino UNO R4 for throttle, steering, watchdog and encoder input |
| Wheel encoder | 8 magnets and 2 Hall-effect sensors in a rear wheel |
| Power | 250 W power bank for compute, 2 x 3S LiPo in series for propulsion |

<img src="docs/media/rc_car_wiring.png" width="840" alt="Power and signal wiring of the RC car">
</details>

## Getting started

These steps run the trail study. For the RC car study, see [`rc_car/README.md`](rc_car/README.md). To explore without GPUs, open the
[interactive replay](https://paint-the-trail.pages.dev/replay/) or the [Anyscale template](templates/cosmos-video-augmentation).

**Requirements:** a Ray 2.60 cluster with NVIDIA GPUs with 80 GB of memory (tested on A100 for the trail study and H100 for the RC car study), shared storage at
`/mnt/cluster_storage`, a Hugging Face account with access to `nvidia/Cosmos-Transfer2.5-2B` and `nvidia/Cosmos-Guardrail1`.

```bash
# 1. Container image and environments
docker build -t offroad-cosmos environments/            # or use environments/Dockerfile as an Anyscale image
UV_CACHE_DIR=/tmp/uv-cache bash environments/build_cosmos_env.sh   # isolated Cosmos 2.5 env on shared storage
uv venv --system-site-packages .venv && uv pip install -e '.[test]'
hf auth login

# 2. Cluster validation and checkpoint staging
.venv/bin/python -m offroad_ray.cli preflight
.venv/bin/python -m offroad_ray.cli env-check configs/pilot.yaml
.venv/bin/python jobs/stage_checkpoints.py

# 3. Data acquisition and clip preparation (Ray Data, CPU)
.venv/bin/python -m offroad_ray.cli fetch   configs/pilot.yaml
.venv/bin/python -m offroad_ray.cli prepare configs/pilot.yaml

# 4. Generation on all GPUs (resumable) and quality review
.venv/bin/python -m offroad_ray.cli generate configs/pilot.yaml --actors 8
.venv/bin/python -m offroad_ray.cli review   configs/pilot.yaml

# 5. Full run, scaling benchmark and report
.venv/bin/python -m offroad_ray.cli generate  configs/main.yaml
.venv/bin/python -m offroad_ray.cli benchmark configs/benchmark.yaml --actors 1 2 4 8
.venv/bin/python -m offroad_ray.cli report

# 6. Interactive application on Ray Serve
.venv/bin/python jobs/serve_demo.py up --replicas 8 --guardrails
.venv/bin/python jobs/serve_demo.py down
```

Conditions live in `configs/conditions*.yaml` (prompts per condition); `configs/conditions_v3.yaml` has the ten
extended ones (dust, golden hour glare, blue hour, blizzard, wildfire smoke, autumn, flooded mud, frost, night rain, drought).
For a guided version with notebooks and a GPU-free replay, see [`templates/cosmos-video-augmentation`](templates/cosmos-video-augmentation).

## Repository layout

```
configs/       run configs and condition prompt sets
environments/  Dockerfile, Cosmos 2.5 / Cosmos 3 env builders
rc_car/        RC car study: Anyscale Job, depth, prompts, video assembly
jobs/          drivers: checkpoint staging, depth probe, latency profile, Serve launcher, bundling
src/offroad_ray/
  dataset/     download, clip planning, manifest
  inference/   CosmosActor, subprocess worker, scheduler
  quality/     metrics, review page, VLM judge
  reporting/   benchmark charts, montages, HTML report
  serve/       Ray Serve app + UI
templates/     Anyscale template version (notebooks, Serve app, CPU replay)
docs/          README media
```

## Ongoing work

- **Depth control vs edge control** on the same clips. The RC car study uses depth on a different video, so it does not answer this yet.
- **Longer RC car videos.** In 12-second tests, objects in some places changed shape after the first 93 frames.
- **Cosmos 3** transfer comparison on the same clips, prompts and seeds.

## Acknowledgments

Alicia Chua, Alexandr Plashchinsky, Nickhil Gupta, Abhishek Sriram, Abhishek Monangi, Pawarit Laosunthara, Omar Shorbaji.

Trail footage: [TartanDrive 2.0](https://theairlab.org/TartanDrive2), AirLab, Carnegie Mellon University, CC BY 4.0.
RC car footage: Anyscale Robotics Lab.
Models: [NVIDIA Cosmos Transfer 2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5), Cosmos-Guardrail1,
Cosmos-Reason1-7B, Qwen3Guard,
Video Depth Anything. Code: Apache-2.0.
