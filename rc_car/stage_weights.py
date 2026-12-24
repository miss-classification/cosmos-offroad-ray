"""Downloads the pinned weights for Cosmos Transfer 2.5 (depth) to shared storage. Jobs then run offline and need no token."""
import os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

FILES = [("nvidia/Cosmos-Transfer2.5-2B", "dea7737ca29dd8d9086413c6dc5724b8250a0bb4", "general/depth/626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt"),
         ("nvidia/Cosmos-Predict2.5-2B", "f176dc95b4a70f53ce01c4b302851595e7322b00", "tokenizer.pth"),
         ("nvidia/Cosmos-Predict2.5-2B", "main", "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt")]
SNAPSHOTS = [("nvidia/Cosmos-Reason1-7B", "3210bec0495fdc7a8d3dbb8d58da5711eab4b423"), ("nvidia/Cosmos-Guardrail1", "d6d4bfa899a71454a700907664f3e88f503950cf"),
             ("Qwen/Qwen3Guard-Gen-0.6B", None), ("google/siglip-so400m-patch14-384", None),
             ("google/siglip2-so400m-patch16-naflex", None)]   # only the depth model needs this one
for repo, rev, f in FILES:
    print("ok", repo, f, os.path.getsize(hf_hub_download(repo, f, revision=rev)) // 10**6, "MB", flush=True)
for repo, rev in SNAPSHOTS:
    snapshot_download(repo, revision=rev); print("ok", repo, flush=True)
d = Path(os.environ["HF_HOME"]) / "cosmos_depth_models/video_depth_anything_vits"; d.mkdir(parents=True, exist_ok=True)
shutil.copy(hf_hub_download("depth-anything/Video-Depth-Anything-Small", "video_depth_anything_vits.pth"), d); print("ok depth estimator")
