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

A static write-up of one entry for the Halo Post-Training Competition. Every measured number on the page comes from `data/results.json` (except two Slack follow-up runs, quoted from the experiment log and marked), which `scripts/build_space_data.py` builds from the eval artifacts. The prose, and a few stated facts such as the base revision and the LoRA ranks, are static text.

- Open `index.html` through the Space, or serve the folder locally (`python -m http.server`) and open it there; opened as a plain file, the browser blocks the data load and the page says so. It needs no build step, network access or third-party script.
- Each benchmark tab has an SVG Pareto plot (attack success against latency or guard cost), the exact metric table for every arm, and the run each number comes from.
- Section 4 shows real transcripts side by side for the base model, the base model under a runtime guard, and the trained LoRA arms.
- Section 3 lists the negative results alongside the wins: which recipes collapsed or regressed, where the submitted adapter only matches the base model (our own held-out splits, AgentDojo Slack), and what the runtime guard, running our own checklist policies, costs in benign utility.

The source of record is the project repository; this Space only holds the rendered write-up and the measured data behind it.
