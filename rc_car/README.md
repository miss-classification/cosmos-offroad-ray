# RC car study: new places from an office drive

Generates the same drive in nine places with Cosmos Transfer 2.5 and depth control. The source video is not included:
use your own recording from a low, forward-facing camera.

| File | Purpose |
|---|---|
| `prepare_input.py` | Converts a 30 fps recording to 1280x720 at 15 fps |
| `stage_weights.py` | Downloads the model weights to shared storage |
| `looks.py` | The nine prompts and the negative prompt |
| `job.py` | Anyscale Job entry: depth once, then one Ray worker per GPU |
| `worker.py` | Runs in the Cosmos environment: depth, generation, checks |
| `job.five.yaml`, `job.four.yaml` | The two Jobs behind the published grid |
| `make_videos.sh`, `label_videos.sh` | Trim, build the 3x3 grid and add labels |

## Run

Requirements: the Cosmos environment and source checkout from [`environments/build_cosmos_env.sh`](../environments/build_cosmos_env.sh) on
`/mnt/cluster_storage/cosmos-offroad`, a Hugging Face account with access to the NVIDIA models, and one node with 4 H100s.

```bash
cd rc_car
ROOT=/mnt/cluster_storage/cosmos-offroad
PY=$ROOT/envs/ct25-v1.5.4-45c6f0fb-cu130-py3.13/venv/bin/python

# 1. Weights (needs Hugging Face access) and input video
HF_HOME=$ROOT/hf_home $PY stage_weights.py
mkdir -p $ROOT/rc && $PY prepare_input.py /path/to/recording.mp4 $ROOT/rc/input.mp4

# 2. Set your cloud and machine types in both YAML files, then submit
anyscale job submit -f job.five.yaml
anyscale job submit -f job.four.yaml

# 3. Assemble the grid (needs both runs)
bash make_videos.sh  ./videos
bash label_videos.sh ./videos
```

For your own video, change `--start` (first frame at 15 fps) and `--run` (a new name for each run), and rewrite the prompts in `looks.py`
to match the shapes in your scene. `--frames` is 93 for one chunk, plus 92 for each further chunk.

## Settings

| Setting | Value |
|---|---|
| Model | Cosmos Transfer 2.5-2B, depth control, not distilled |
| Steps, guidance, seed | 35, 3, 2025 |
| Control strength | 0.6 |
| Output | 1280x704, 15 fps |
| Guardrails | On. All nine outputs passed |
| Time | 318 to 320 s per 93-frame clip on one H100, including checks. About 600 s for 185 frames |
| Peak GPU memory | 53 GB |

The published grid shows frames 330 to 422. Five places come from a 185-frame run and are trimmed to the first 93 frames. Four come from a 93-frame run.

## Lessons

- Remove robots and cameras from the prompt. The phrase "mounted on a robot" likely caused the model to draw one at the bottom of the picture.
- Name the large shapes. Prompts that only described the place kept the office layout.
- Review the first 93 frames separately from the rest. In three of five 12-second videos, objects changed shape after that point.
