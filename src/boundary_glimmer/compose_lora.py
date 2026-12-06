"""Exact composition of two sequential PEFT LoRA adapters (A1,B1) -> merge -> (A2,B2) into one PEFT LoRA adapter.

When Stage-1 SFT trains rank-r1 LoRA (scale s1 = alpha1/r1) on base W0 -> merged W1 = W0 + s1 * B1 @ A1,
and Stage-2 GRPO trains rank-r2 LoRA (scale s2 = alpha2/r2) on the exact same linear modules of W1 ->
W2 = W0 + s1 * B1 @ A1 + s2 * B2 @ A2.
Concatenating B = [sqrt(s1/s)*B1, sqrt(s2/s)*B2] along dim 1 and A = [sqrt(s1/s)*A1; sqrt(s2/s)*A2] along dim 0
with rank r = r1 + r2 and lora_alpha = s * r reproduces W2 identically on top of stock W0 — zero 60 GB
checkpoint duplication and instant vLLM serving with --max-lora-rank (r1 + r2).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def compose_lora_dirs(adapter1_dir: Path, adapter2_dir: Path, out_dir: Path) -> dict:
    """Compose two PEFT LoRA directories into a single exact rank-(r1+r2) PEFT adapter directory."""
    from safetensors.torch import load_file, save_file
    import torch

    cfg1 = json.loads((adapter1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((adapter2_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg1.get("peft_type") != "LORA" or cfg2.get("peft_type") != "LORA":
        raise ValueError("Both adapters must have peft_type == 'LORA'")

    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    r_out = r1 + r2
    # Keep standard scaling s_out = s1 (when s1 == s2, multipliers are exactly 1.0!).
    s_out = s1
    alpha_out = int(round(s_out * r_out))
    s_out = alpha_out / r_out
    m1 = math.sqrt(s1 / s_out)
    m2 = math.sqrt(s2 / s_out)

    w1 = load_file(str(adapter1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(adapter2_dir / "adapter_model.safetensors"))
    if set(w1.keys()) != set(w2.keys()):
        raise ValueError(f"Adapter key mismatch: only_in_1={len(set(w1)-set(w2))}, only_in_2={len(set(w2)-set(w1))}")

    composed = {}
    for key in sorted(w1.keys()):
        t1, t2 = w1[key], w2[key]
        if ".lora_A." in key:
            # Shape: [r, in_features] -> concat along dim 0
            c = torch.cat([t1.float() * m1, t2.float() * m2], dim=0).to(t1.dtype)
        elif ".lora_B." in key:
            # Shape: [out_features, r] -> concat along dim 1
            c = torch.cat([t1.float() * m1, t2.float() * m2], dim=1).to(t1.dtype)
        else:
            raise ValueError(f"Unexpected LoRA weight key: {key}")
        composed[key] = c.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = alpha_out
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer / chat template files from adapter2 (or adapter1) for completeness
    for name in ("chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        src = adapter2_dir / name if (adapter2_dir / name).is_file() else adapter1_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    return {"r": r_out, "lora_alpha": alpha_out, "tensors": len(composed), "out_dir": str(out_dir)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--adapter1", type=Path, required=True)
    p.add_argument("--adapter2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(compose_lora_dirs(args.adapter1, args.adapter2, args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
