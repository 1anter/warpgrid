#!/usr/bin/env python3
"""Assemble a zero-copy symlinked mixed Q3+Q2 Qwen4 checkpoint directory.

Given existing Q3_G32_SYM_FP8 and Q2_G32_SYM_FP8 checkpoints on disk, builds a
mixed directory whose `model.safetensors.index.json` routes the selected
`--q3-layers` to Q3 shards and all remaining MoE layers to Q2 shards.
"""
import argparse
import json
import os
import re
from pathlib import Path

LAYER_EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.")


def parse_layers(spec: str, n_layers: int = 40) -> set[int]:
    out: set[int] = set()
    if not spec.strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return {x for x in out if 0 <= x < n_layers}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--q3-dir", required=True, help="Path to Qwen4 Q3_G32 checkpoint dir")
    ap.add_argument("--q2-dir", required=True, help="Path to Qwen4 Q2_G32 checkpoint dir")
    ap.add_argument("--out-dir", required=True, help="Output mixed checkpoint dir")
    ap.add_argument("--q3-layers", default="0-3,36-39",
                    help="Comma/range list of layers kept in Q3 (default: 0-3,36-39)")
    ap.add_argument("--num-layers", type=int, default=40)
    args = ap.parse_args()

    q3_dir = Path(args.q3_dir)
    q2_dir = Path(args.q2_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    q3_layers = parse_layers(args.q3_layers, args.num_layers)
    idx_q3 = json.loads((q3_dir / "model.safetensors.index.json").read_text())
    idx_q2 = json.loads((q2_dir / "model.safetensors.index.json").read_text())

    wm_q3 = idx_q3["weight_map"]
    wm_q2 = idx_q2["weight_map"]

    new_wm: dict[str, str] = {}
    used_shards: set[str] = set()
    for k, v in wm_q3.items():
        m = LAYER_EXPERT_RE.match(k)
        if not m or int(m.group(1)) in q3_layers:
            new_wm[k] = v
            used_shards.add(v)
    for k, v in wm_q2.items():
        m = LAYER_EXPERT_RE.match(k)
        if m and int(m.group(1)) not in q3_layers:
            new_wm[k] = v
            used_shards.add(v)

    for p in out_dir.iterdir():
        if p.is_symlink() or p.is_file():
            p.unlink()

    for p in q3_dir.iterdir():
        if p.name in ("model.safetensors.index.json", "warpgrid_quant.json"):
            continue
        if p.name.startswith("model-moe-q3-") and p.name not in used_shards:
            continue
        os.symlink(p.resolve(), out_dir / p.name)

    for p in q2_dir.iterdir():
        if p.name.startswith("model-moe-q2-") and p.name in used_shards:
            os.symlink(p.resolve(), out_dir / p.name)

    out_idx = {"metadata": idx_q3.get("metadata", {}), "weight_map": new_wm}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2))

    meta = {
        "format": "qwen4_moe_mixed_q3_q2_g32_sym_fp8",
        "q3_layers": sorted(q3_layers),
        "q2_layers": sorted(set(range(args.num_layers)) - q3_layers),
        "num_q3_layers": len(q3_layers),
        "num_q2_layers": args.num_layers - len(q3_layers),
    }
    (out_dir / "warpgrid_quant.json").write_text(json.dumps(meta, indent=2))
    print(f"Created {out_dir}: {len(q3_layers)} Q3 layers + {args.num_layers - len(q3_layers)} Q2 layers, "
          f"{len(new_wm)} tensors, {len(used_shards)} shards")


if __name__ == "__main__":
    main()
