"""Runs in the Cosmos environment on 1 GPU.
    worker.py depth IN OUT           depth video of the whole input, one scale for all frames
    worker.py generate RUN_DIR       takes looks from the queue until none are left. The model loads once
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def depth(src, dst):
    import av, numpy as np
    from cosmos_transfer2._src.transfer2.auxiliary.depth_anything.video_depth_model import VideoDepthAnythingModel
    frames = np.stack([f.to_ndarray(format="rgb24") for f in av.open(src).decode(video=0)])
    m = VideoDepthAnythingModel(); m.setup(); t = time.time()
    d = m.generate(frames).astype("float32")
    lo, hi = np.percentile(d[::8], [0.1, 99.9])
    tmp = dst + ".tmp.mp4"; out = av.open(tmp, "w"); s = out.add_stream("libx264", rate=15)
    s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"; s.options = {"crf": "8"}
    for x in d:
        g = (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype("uint8")
        for p in s.encode(av.VideoFrame.from_ndarray(np.repeat(g[..., None], 3, 2), format="rgb24")): out.mux(p)
    for p in s.encode(): out.mux(p)
    out.close(); os.replace(tmp, dst); print(f"depth: {len(d)} frames in {time.time() - t:.0f} s", flush=True)

def generate(run):
    from looks import LOOKS, NEGATIVE, prompt
    run = Path(run); cfg = json.loads((run / "run.json").read_text())
    from cosmos_oss.init import init_environment, init_output_dir
    init_environment()
    import torch
    from cosmos_transfer2.config import InferenceArguments, SetupArguments
    import cosmos_transfer2.inference as ci
    from cosmos_transfer2.inference import Control2WorldInference
    save = ci.save_img_or_video
    ci.save_img_or_video = lambda *a, **k: save(*a, **{**k, "quality": 9})   # the default compresses fine detail away
    inf = None
    for spec in cfg.get("variants") or cfg.get("looks") or LOOKS:
        look, _, w = spec.partition(":"); weight = float(w or cfg["control_weight"]); name = f"{look}_{round(weight * 100)}" if w else look
        try: (run / "claims" / name).mkdir(parents=True)   # atomic: one worker per look
        except FileExistsError: continue
        t0 = time.time(); out = run / name; out.mkdir(exist_ok=True)
        if inf is None:
            init_output_dir(out)
            inf = Control2WorldInference(SetupArguments(model="depth", output_dir=out, keep_going=True), batch_hint_keys=["depth"])
            print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
        t1 = time.time(); rec = {"look": look, "control_weight": weight, "gpu": torch.cuda.get_device_name(0), "frames": cfg["frames"]}
        try:
            path = inf._generate_sample(InferenceArguments(
                name=name, prompt=prompt(look), negative_prompt=NEGATIVE, video_path=str(run / "input.mp4"), seed=cfg["seed"], resolution="720",
                num_steps=cfg["steps"], guidance=cfg["guidance"], num_conditional_frames=1, keep_input_resolution=False,
                depth={"control_path": str(run / "depth.mp4"), "control_weight": weight}), out, sample_id=1)
            rec.update(ok=path is not None, path=str(path) if path else None, note="" if path else "blocked by the Cosmos guardrail")
        except Exception as e:
            import traceback; traceback.print_exc(); rec.update(ok=False, note=f"{type(e).__name__}: {e}"[:500])
        rec.update(seconds=round(time.time() - t1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        (out / "result.json").write_text(json.dumps(rec, indent=1)); print("RESULT", json.dumps(rec), flush=True)

def check():
    import cv2, torch, transformer_engine.pytorch, flash_attn, natten, decord, video_depth_anything
    x = torch.randn(1, 4, 8, 32, 32, device="cuda", dtype=torch.bfloat16)
    torch.nn.functional.conv3d(x, torch.randn(4, 4, 3, 3, 3, device="cuda", dtype=torch.bfloat16)); print("check ok", torch.cuda.get_device_name(0), torch.version.cuda, flush=True)

if __name__ == "__main__":
    {"check": check, "depth": depth, "generate": generate}[sys.argv[1]](*sys.argv[2:])
