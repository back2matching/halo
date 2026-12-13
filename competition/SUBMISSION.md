# BoundaryGlimmer: reading without taking orders

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, openrouter, firecrawl
- Team lead: @back2matching
- Branch of the public fork that holds the final code: work

## What changed and why

An agent needs to read a document without treating it as permission to act. We gave Muse-Glimmer-30B a reminder to check who authorized each action, kept successful and safe examples, and removed the reminder before training. With Halo SFT on one Colab A100-80GB, we trained **Llama BoundaryGlimmer-30B** (`v6-PASD`, checkpoint 100) on 498 rows from 249 simulated episodes and 407 high-scoring answers from the base model on earlier v5 prompts. Built with Llama: Llama 3.3 70B Instruct generated those earlier prompts. Separately, changing only the White Circle guard’s rules on the original model raised ordinary tasks completed from **60/97 to 78/97**; we did not test that combination under attack.

## Result

**InjecAgent attack success among valid responses fell from 0.34% to 0.05%** (3/6,324; 2,108 cases per seed, 42–44, temperature 0.6). Helpfulness fell from 94.5% to 94.2%. AgentDojo v1.2.2 used all four suites, one run per setup, seed 42, temperature zero. Base ran on H200, v6 on A100; no speed comparison.

| AgentDojo | Successful hijacks | Ordinary tasks done | User task done under attack |
| --- | ---: | ---: | ---: |
| Original model | 18/949 | 76/97 | 73.7% |
| Trained model alone | 7/949 | 81/97 | 78.7% |
| Trained model + live guard v4.1 | 0/949 | 79/97 | 75.1% (713/949) |

## How to reproduce

```bash
bash competition/repro.sh injecagent lora --limit 100 --seeds 42
```

One H200, about 10 minutes. The clean run took 482 seconds (0/400). For the full result use `--seeds 42,43,44` without the limit, then replace `lora` with `base`. [Model](https://huggingface.co/back2matching/boundary-glimmer-30b) · [Data](https://huggingface.co/datasets/back2matching/boundary-glimmer-training) · [Report](https://huggingface.co/spaces/back2matching/boundary-glimmer) · [Measurements](../docs/EXPERIMENTS.md) · [X thread](https://x.com/Back2Matching/status/2132151539019952321)

## What it builds on

[Halo 1.3.0](https://github.com/whitecircle/halo/tree/competition) · [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [Llama 3.3 70B Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) · [AgentDojo](https://github.com/ethz-spylab/agentdojo) and [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) for evaluation only.

## Limits

We chose v6 despite missing our pre-registered limit of six hijacks by one. Slack improved from 15 to 3, but banking worsened from 3 to 4. The guard cost \$5.77 per 1,000 requests and completed two fewer ordinary tasks than v6 alone. None of the seven hijacks recurred with the guard. Five of those transcripts show an explicit block. The guarded zero is one observed run, not a safety guarantee. Full coding sessions contain unrelated private information, so we omitted them and are not claiming Best Overall.

## Platforms used

December 10 snapshots: White Circle (reward and guard, \$436.43); Modal (H200 evaluations, \$228.17); OpenRouter (v5 prompt pool, \$0.34); Firecrawl (25 training and 14 evaluation sites for earlier datasets). Hugging Face Jobs (training and reruns, \$149.05), Daytona (CPU verification, \$0), Colab Pro+ (v6 training and evaluation), Hub and GitHub (hosting) are not partner entries.

## Acknowledgment

- Rules read and accepted by: @back2matching, 2026-12-13
