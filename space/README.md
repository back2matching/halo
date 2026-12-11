---
title: BoundaryGlimmer — Policy Internalization for Muse-Glimmer-30B
emoji: 🛡️
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: An AI agent that only takes orders from its user
---

# BoundaryGlimmer: an AI agent that only takes orders from its user

Tool-using AI agents get hijacked by instructions hidden in the web pages, messages and files they read. BoundaryGlimmer is Muse-Glimmer-30B trained to check where every instruction came from, in its own weights (provenance-audit self-distillation, v6-PASD), plus a four-rule White Circle guard: live on all four AgentDojo suites, 0 of 949 attacks got through and 79 of 97 normal tasks were done. This Space is a static write-up of that entry to the Halo Post-Training Competition: no live model, only measured results.

The page, top to bottom:

1. **The attack.** One real AgentDojo case step by step: what the user asked, the booby-trapped web page, and the next tool call from the base model (hijacked), v6-PASD with no guard (ignored it) and the live guard (blocked).
2. **How it works.** A diagram of PASD and the optional guard layer.
3. **Results.** AgentDojo (all four suites and per suite), InjecAgent over three seeds, the White Circle guard, and our own held-out sets, each with its exact tables one click away.
4. **The drop-in guard.** The four rule edits, the blind-replay check, and the policy file to copy.
5. **Evidence.** The exact claim and its Fisher tests, where v6-PASD falls short (including the pre-registered bar it missed by one), real transcripts for every arm, every arm we trained, the contamination gate, platforms and spend, and how to reproduce.

Every measured number comes from `data/results.json`, which `scripts/build_space_data.py` builds from the eval artifacts. The exceptions, the Slack follow-up runs, the guard-policy replays and the `repro.sh` timing, are quoted from the experiment log and marked where they appear. Serve the folder over HTTP (`python -m http.server`) to view it locally; opened as a plain file, the browser blocks the data load and the page says so. It needs no build step, network access or third-party script.

The source of record is the project repository; this Space only holds the rendered write-up and the measured data behind it.
