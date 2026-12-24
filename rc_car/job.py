"""Anyscale Job: depth for the whole video once, then all looks on the GPUs.
    job.py --run pilot --start 330 --frames 185      frames of the 15 fps input. 93 for the first chunk, 92 for each next one
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import ray
ROOT = Path("/mnt/cluster_storage/cosmos-offroad"); SRC = ROOT / "src/cosmos-transfer2.5-45c6f0fb4c21"
PY = ROOT / "envs/ct25-v1.5.4-45c6f0fb-cu130-py3.13/venv/bin/python"
CU = PY.parents[1] / "lib/python3.13/site-packages/nvidia/cu13"   # CUDA libraries of the environment

@ray.remote(num_gpus=1, num_cpus=8, max_retries=0)
def child(code, log, *args):
    subprocess.run("flock /tmp/apt.lock bash -c 'command -v ffmpeg >/dev/null && ldconfig -p | grep -q libGL.so.1 || { sudo apt-get update -qq; "
                   "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libgl1 libglib2.0-0 libegl1 libgomp1 >/dev/null; }'", shell=True, check=True)
    env = {"PATH": f"{PY.parent}:/usr/local/bin:/usr/bin:/bin:/usr/local/nvidia/bin", "HOME": "/home/ray", "USER": "ray", "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": str(SRC), "NVRTC_HOME": str(CU), "CUDA_HOME": str(CU), "LD_LIBRARY_PATH": f"{CU}/lib:/usr/local/nvidia/lib64", "HF_HOME": str(ROOT / "hf_home"), "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
           "COSMOS_EXPERIMENTAL_CHECKPOINTS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open(log, "w") as f:
        rc = subprocess.run([str(PY), f"{code}/worker.py", *args], cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, Path(log).read_text(errors="replace")[-2500:]

def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--start", type=int, default=0); p.add_argument("--frames", type=int, default=1447)
    p.add_argument("--gpus", type=int, default=8); p.add_argument("--steps", type=int, default=35); p.add_argument("--guidance", type=int, default=3)
    p.add_argument("--control-weight", type=float, default=1.0); p.add_argument("--seed", type=int, default=2025); p.add_argument("--looks", nargs="*", default=[])
    p.add_argument("--variants", nargs="*", default=[], help="look:strength, for example warehouse:0.6. Replaces --looks and --control-weight")
    a = p.parse_args(); run = ROOT / "rc/runs" / a.run
    if run.exists(): sys.exit(f"{run} exists: use a new --run name")
    (run / "logs").mkdir(parents=True); code = shutil.copytree(".", run / "code")
    (run / "run.json").write_text(json.dumps(vars(a), indent=1)); ray.init(); t0 = time.time()
    for i, (rc, tail) in enumerate(ray.get([child.remote(str(code), str(run / f"logs/check{i}.log"), "check") for i in range(a.gpus)])):
        print(f"gpu{i} {tail.strip().splitlines()[-1] if tail.strip() else ''}", flush=True)
        if rc: sys.exit(f"gpu{i} check failed\n{tail}")
    full = ROOT / "rc/depth.mp4"
    if not full.exists():
        rc, tail = ray.get(child.remote(str(code), str(run / "logs/depth.log"), "depth", str(ROOT / "rc/input.mp4"), str(full)))
        print(tail, flush=True)
        if rc: sys.exit("depth failed")
    for n, s in (("input.mp4", ROOT / "rc/input.mp4"), ("depth.mp4", full)): trim(s, run / n, a.start, a.frames)
    print(f"inputs ready after {time.time() - t0:.0f} s", flush=True)
    res = ray.get([child.remote(str(code), str(run / f"logs/gpu{i}.log"), "generate", str(run)) for i in range(a.gpus)])
    recs = [json.loads(f.read_text()) for f in sorted(run.glob("*/result.json"))]
    for r in recs: print("RESULT", json.dumps(r), flush=True)
    for i, (rc, tail) in enumerate(res):
        if rc: print(f"gpu{i} rc={rc}\n{tail}", flush=True)
    want = len(a.variants) or len(a.looks) or 9; good = sum(r["ok"] for r in recs); print(f"{good} of {want} looks after {time.time() - t0:.0f} s", flush=True)
    return 0 if good == want else 1

def trim(src, dst, start, frames):
    subprocess.run([str(PY), "-I", "-c", """
import av, sys
src, dst, start, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
o = av.open(dst, "w"); s = None
for i, f in enumerate(av.open(src).decode(video=0)):
    if i < start: continue
    if i >= start + n: break
    if s is None: s = o.add_stream("libx264", rate=15); s.width, s.height, s.pix_fmt, s.options = f.width, f.height, "yuv420p", {"crf": "8"}
    for p in s.encode(av.VideoFrame.from_ndarray(f.to_ndarray(format="rgb24"), format="rgb24")): o.mux(p)
for p in s.encode(): o.mux(p)
o.close()""", str(src), str(dst), str(start), str(frames)], check=True)

if __name__ == "__main__":
    sys.exit(main())
