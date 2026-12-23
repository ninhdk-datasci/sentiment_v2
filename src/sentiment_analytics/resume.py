"""Kiểm tra trước khi train: có checkpoint cũ không, có được phép resume không."""
from __future__ import annotations
 
import json
import re
import sys
from pathlib import Path
from typing import Optional
 
from  sentiment_analytics.config import RESUME_STRICT_KEYS
 
 
def find_valid_checkpoint(out_dir) -> Optional[str]:
    """Find the latest intact checkpoint. Do not use HF's get_last_checkpoint because
    it only looks at folder names: if killed mid-write, a half-written checkpoint-N would
    still be selected and resume would crash. trainer_state.json is written last by Trainer,
    so its presence means the checkpoint was fully written."""
    found = []  # Collect all checkpoint-<number> directories
    for d in Path(out_dir).glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m and d.is_dir():
            found.append((int(m.group(1)), d))
    #  Iterate from newest to oldest, return the first checkpoint containing trainer_state.json
    for _, d in sorted(found, reverse=True):
        if (d / "trainer_state.json").exists():
            return str(d)
        print(f"[!] Skip {d.name}: incomplete checkpoint (the save was interrupted).")
    return None
 
 
def prepare_resume(args, out_dir: Path) -> Optional[str]:
    """Return the checkpoint path to resume from (or None if training from scratch)."""
    out_dir.mkdir(parents=True, exist_ok=True) # Create the output directory if it does not exist
    cfg_path = out_dir / "run_config.json" # Path to the file storing the previous run's config
    last = find_valid_checkpoint(out_dir)  # Find the latest valid checkpoint

    # If an old checkpoint exists but --resume is not set -> exit
    if last and not args.resume:
        sys.exit(f"[!] A checkpoint already exists in {out_dir} (latest: {Path(last).name}). Add --resume to continue training."
                 f"Or use a different --output_dir or delete the old directory to train from scratch.")
 
    if last:
        old = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        new = vars(args)
        diff = {k: (old.get(k), new.get(k)) for k in RESUME_STRICT_KEYS if old.get(k) != new.get(k)}
        if diff:
            sys.exit(f"[!] Parameters differ from the previous training run; resume is not possible: {diff}")
        print(f"[resume] {last}")
        return last
 
    if args.resume:
        print("[resume] No checkpoint found; starting training from scratch.")
    cfg_path.write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))
    return None
 