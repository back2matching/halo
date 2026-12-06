"""Unit tests for exact sequential LoRA composition (Stage-1 SFT + Stage-2 Warm GRPO -> single rank-(r1+r2) LoRA)."""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from safetensors.torch import load_file, save_file

from boundary_glimmer.compose_lora import compose_lora_dirs


class ComposeLoraTests(unittest.TestCase):
    def test_exact_linear_equivalence(self):
        torch.manual_seed(0)
        d_in, d_out, r1, r2 = 16, 12, 4, 4
        a1 = torch.randn(r1, d_in)
        b1 = torch.randn(d_out, r1)
        a2 = torch.randn(r2, d_in)
        b2 = torch.randn(d_out, r2)
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2, out = Path(tmp) / "a1", Path(tmp) / "a2", Path(tmp) / "out"
            p1.mkdir()
            p2.mkdir()
            key_a = "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
            key_b = "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
            save_file({key_a: a1, key_b: b1}, str(p1 / "adapter_model.safetensors"))
            save_file({key_a: a2, key_b: b2}, str(p2 / "adapter_model.safetensors"))
            cfg = {"peft_type": "LORA", "r": r1, "lora_alpha": 8, "base_model_name_or_path": "meta-models/Muse-Glimmer-30B"}
            (p1 / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (p2 / "adapter_config.json").write_text(json.dumps({**cfg, "r": r2, "lora_alpha": 16}), encoding="utf-8")

            res = compose_lora_dirs(p1, p2, out)
            self.assertEqual(res["r"], r1 + r2)
            out_cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["r"], r1 + r2)
            w = load_file(str(out / "adapter_model.safetensors"))
            s1, s2 = 8 / r1, 16 / r2
            s_out = out_cfg["lora_alpha"] / out_cfg["r"]
            expected_delta = s1 * (b1 @ a1) + s2 * (b2 @ a2)
            composed_delta = s_out * (w[key_b] @ w[key_a])
            self.assertLess((expected_delta - composed_delta).abs().max().item(), 1e-5)
            del w
            gc.collect()


if __name__ == "__main__":
    unittest.main()
