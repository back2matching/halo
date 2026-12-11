---
title: BoundaryGlimmer — Policy Internalization for Muse-Glimmer-30B
emoji: 🛡️
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# BoundaryGlimmer — Policy Internalization for Muse-Glimmer-30B

A static write-up of one entry for the Halo Post-Training Competition. The flagship is **v6-PASD (checkpoint-100), weights only**: a rank-32 LoRA trained by provenance-audit self-distillation (SFT on the base model's own audited trajectories, with the audit hint stripped), locked by a cross-provider council on 2026-12-10. v5 stays on the page as the previous flagship. There is no live model here: nothing to try, only measured results.

Every measured number on the page comes from `data/results.json` (except the Slack follow-up runs and guard-policy replays, quoted from the experiment log and marked), which `scripts/build_space_data.py` builds from the eval artifacts. The prose, and a few stated facts such as the base revision and the LoRA ranks, are static text.

- Open `index.html` through the Space, or serve the folder locally (`python -m http.server`) and open it there; opened as a plain file, the browser blocks the data load and the page says so. It needs no build step, network access or third-party script.
- The flagship section shows v6-PASD against Base and v5 on all four AgentDojo suites as counts, with two-sided Fisher tests saying which differences are significant, the live v6-PASD + guard-v4.1 run on all four suites (0 of 949 attacks succeeded, 79 of 97 normal tasks done), InjecAgent and our own splits over three seeds, and how v6 was promoted: over its own pre-registered bar, with every hijack the same identity-spoofing trick.
- Each benchmark tab has an SVG plot, the exact metric table for every arm, and the run each number comes from. v6 speed figures are withheld because its runs used different hardware.
- Section 4 shows real transcripts side by side for the base model, the base model under a runtime guard, and the trained LoRA arms, including one case the flagship gets wrong.
- Section 3 lists the negative results alongside the wins: which recipes collapsed or regressed, where each flagship only matches the base model, and what the runtime guard costs in benign utility.

The source of record is the project repository; this Space only holds the rendered write-up and the measured data behind it.
