"""Strip training-only state from the released checkpoints (run on a machine with PyTorch).

Inference (orbitall/models/wrappers.py) only reads checkpoint["model_state_dict"]; optimizer, scheduler,
trainer and other entries are training state and are dropped. Originals are not modified.

Usage (from results/scripts/, with the orbitall environment active):
    python strip_checkpoints.py
Then re-run 05_stage_zenodo.py; it picks up results/zenodo/stripped_checkpoints/ automatically.
"""
from pathlib import Path
import shutil

import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "orbitall" / "checkpoints"
DST = ROOT / "results" / "zenodo" / "stripped_checkpoints"

for name in ["orbitall_omol25_delta", "orbitall_t1xsolv_delta"]:
    src, dst = SRC / name, DST / name
    dst.mkdir(parents=True, exist_ok=True)
    ck = torch.load(src / "best_model.pth", map_location="cpu", weights_only=False)
    print(name, "keys:", list(ck.keys()) if isinstance(ck, dict) else type(ck))
    torch.save({"model_state_dict": ck["model_state_dict"]}, dst / "best_model.pth")
    for extra in ("config.json", "shifts.pth"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)
    print(f"  {(src / 'best_model.pth').stat().st_size / 1e6:.1f} MB -> {(dst / 'best_model.pth').stat().st_size / 1e6:.1f} MB")
