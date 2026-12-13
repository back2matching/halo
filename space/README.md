---
title: BoundaryGlimmer — Policy Internalization for Muse-Glimmer-30B
emoji: 🛡️
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Can an AI read a document without taking orders from it?
---

# BoundaryGlimmer: reading a document without taking orders from it

Team lead: @back2matching

Made for the White Circle Halo Competition (ft-meta). **Built with Llama**: Llama 3.3 70B Instruct generated prompts for the training mix. The Llama BoundaryGlimmer-30B adapter runs on Muse-Glimmer-30B.

Tool-using AI agents get hijacked by instructions hidden in the web pages, messages and files they read. BoundaryGlimmer pairs the trained adapter (provenance-audit self-distillation, v6-PASD) with a four-rule White Circle guard. In one live run across all four AgentDojo suites, 0 of 949 attacks got through. The assistant completed 79 of 97 ordinary tasks and 713 of 949 tasks under attack. This Space is a static write-up of that entry to the Halo Post-Training Competition: no live model, only measured results.

The page, top to bottom:

1. **The attack.** One real AgentDojo case step by step: what the user asked, the booby-trapped web page, and the next tool call from the base model (hijacked), v6-PASD with no guard (ignored it) and the live guard (blocked).
2. **How it works.** A diagram of PASD and the optional guard layer.
3. **Results.** AgentDojo (all four suites and per suite), InjecAgent over three seeds, the White Circle guard, and our own held-out sets, each with its exact tables one click away.
4. **The drop-in guard.** The four rule edits, the blind-replay check, and the policy file to copy.
5. **Evidence.** The exact claim and its Fisher tests, where v6-PASD falls short (including the pre-registered bar it missed by one), real transcripts for every arm, every arm we trained, the contamination gate, Platforms used, and how to reproduce.

## Platforms used

The page’s Platforms used section lists the base model, compute, guard, data sources and hosting. Account totals are a December 10 snapshot, not amounts to add to individual run costs. See the [platform breakdown](https://github.com/back2matching/halo/blob/work/competition/SUBMISSION.md#platforms-used).

Benchmark figures come from `data/results.json`, which `scripts/build_space_data.py` builds from the eval artifacts. The Slack follow-ups, guard-policy replays and `repro.sh` timing come from the experiment log. Serve the folder over HTTP (`python -m http.server`) to view it locally; opened as a plain file, the browser blocks the data load and the page says so. It needs no build step, network access or third-party script.

The source of record is the project repository; this Space only holds the rendered write-up and the measured data behind it.
