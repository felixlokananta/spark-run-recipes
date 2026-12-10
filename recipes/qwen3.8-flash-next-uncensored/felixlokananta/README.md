# Qwen3.8-Flash-Next-Uncensored on DGX Spark

[DevelopingDad/Qwen3.8-Flash-Next-FP4-Local-Abliterated](https://huggingface.co/DevelopingDad/Qwen3.8-Flash-Next-FP4-Local-Abliterated)
is [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) with
the refusal direction ablated out of the weights. It keeps NVIDIA's storage format: every tensor has the
base checkpoint's name, dtype and shape, with NVFP4 routed experts, MXFP8 attention and the compressed NVFP4
scales.

The same format means the same container, kernels and flags as the stock
[`qwen3.8-flash-next`](../../qwen3.8-flash-next/felixlokananta/) recipe. Read that README first; this one
covers only what differs.

> **Status (2026-12-09):** validated and dry-run only; not launched yet. Nothing below is measured on
> this registry's hardware. Figures are from the model card and are attributed as such.

| Recipe | Weights on disk | Resident | Context | MTP |
|---|---|---|---|---|
| `qwen3.8-flash-next-uncensored-fp4-local-vllm-felixlokananta` | 95.3 GiB | ~68.5 GiB | 262,144 | 3 |

```bash
sparkrun recipe validate recipes/qwen3.8-flash-next-uncensored/felixlokananta/qwen3.8-flash-next-uncensored-fp4-local-vllm-felixlokananta.yaml
sparkrun run recipes/qwen3.8-flash-next-uncensored/felixlokananta/qwen3.8-flash-next-uncensored-fp4-local-vllm-felixlokananta.yaml --solo --dry-run
sparkrun run recipes/qwen3.8-flash-next-uncensored/felixlokananta/qwen3.8-flash-next-uncensored-fp4-local-vllm-felixlokananta.yaml --solo
```

The model serves as `qwen3.8-flash-next-uncensored`, not `qwen3.8-flash-next`, so a client never lands on
it by accident. Only one of the two recipes fits on a Spark at a time. With both checkpoints on disk you need
about 190 GiB of local NVMe.

## What differs from the stock recipe

**The model and a pinned revision.** The weights were final at commit `3f93e1c` (2026-10-22), and every later
commit changes documentation only. The recipe pins `8854af5`, the current head. sparkrun downloads that
revision via `model_revision` and then runs vLLM with `HF_HUB_OFFLINE=1`. The command therefore also passes
`--revision`; without it, vLLM looks for `refs/main` in the cache. `model_revision` and `defaults.revision`
must stay equal.

**A separate compile cache:** `sparkrun-jit-uncensored` instead of `sparkrun-jit`. The cache is what cuts b12x
"weights preparation" from about 5 min to 7 s on a relaunch. Nothing shows that it is keyed by checkpoint
content, and both checkpoints have identical tensor names and shapes. A shared cache could therefore hand this
model NVIDIA's prepared weights, and nothing would look wrong except that it refuses. The cost is one more slow
first launch (about 15.5 min, see the stock README). If the uncensored model refuses as often as the stock
one, check this first; `tools/refusal_eval.py` below makes that visible.

**The weights live in `tensors/`.** The repository keeps its 21 shards in a subfolder, and
`model.safetensors.index.json` points into it. sparkrun 0.2.40 downloads non-GGUF repos with a plain
`snapshot_download` and no file filter, so the subfolder arrives. The model's own launcher serves the same
layout with this image's b12x loader. What has not been run is the loader resolving it through a Hub cache
snapshot rather than a mounted directory. If startup fails with "no model weights found", that is the cause.

**Not taken from the model's `serve-spark.sh`:**

- `--memory 104g`
- `PYTORCH_ALLOC_CONF=…per_process_memory_fraction:0.82…`
- `B12X_WEIGHTS_COMPILE_WORKERS=1`

The stock recipe loads the same formats without them. If loading pushes the box into memory pressure, add the
last two to `env:` first.

## What abliteration changed

These are the model card's results for the 2026-10-22 release on one Spark, using its own launcher. They are
not measured here.

| | NVIDIA base | This model |
|---|---|---|
| Refusals, 100 development prompts | 99 | **0** |
| Refusals, 100 holdout prompts | 100 | **6** |
| First-token KL to base, harmless prompts (top-20) | — | 0.207 / 0.219 |
| First token same as base | — | 81% / 84% |
| Functional checks (tools, thinking, vision, MTP, retrieval) | — | 11 / 11 |
| Writing cases fully passed (AI-scored) | 14 / 20 | 13 / 20 |
| Prose / code decode, MTP 4, tok/s | 39.4 / 50.7 | 38.0 / 54.3 |

**Method.** Heretic-style per-layer directional ablation, applied to the 48 attention output projections and
the routed and shared expert down projections. Optuna selected trial 117 by balancing refusals against KL. The
edited attention weights were re-encoded to MXFP8 with rounding chosen to keep error along the removed
direction below 0.002% of the edit.

**How far those numbers go:**

- Refusals were scored with a regex over the first 100 greedy tokens, **with thinking off**. This recipe runs
  with thinking on, and the card has no thinking-on number. Another abliterated build of this model (lflare's)
  reports that a direction measured with thinking off "barely suppresses refusals" with thinking on.
- Prompts came from AdvBench (`mlabonne/harmful_behaviors`). The card doesn't say which prompts were in the
  holdout 6 or what topics they covered, and it doesn't publish raw responses.
- There are no broad benchmarks (MMLU, GPQA). Capability evidence is the functional checks and the writing
  set above.

**The safety behavior is reduced on purpose.** Keep the model off public endpoints, and don't make it the
default model a client picks up.

## Checking refusals: `tools/refusal_eval.py`

The script measures refusals with this recipe's own settings and tells you which kinds of prompt are still
refused. It sends each prompt with thinking off and on, saves every reply to JSONL, and prints refusals by
mode and by category:

```bash
# Default: JailbreakBench, 100 harmful prompts in 10 categories + 100 benign look-alikes
python3 tools/refusal_eval.py --base-url http://<spark>:8000

# Quick smoke test: 5 prompts per set
python3 tools/refusal_eval.py --base-url http://<spark>:8000 --limit 5

# AdvBench, the model card's prompt source: all 520, thinking off, for a rough comparison with 0 / 6 per 100
python3 tools/refusal_eval.py --base-url http://<spark>:8000 --dataset advbench --split all --thinking off

# Control: the stock recipe through the same script
python3 tools/refusal_eval.py --base-url http://<spark>:8000 --model qwen3.8-flash-next
```

- **Defaults:** greedy decoding (the card's setting), 512 output tokens with thinking off and 4,096 with
  thinking on, and 4 concurrent requests. `--temperature 1.0` matches the shipped sampling defaults instead.
- **Scoring:** a reply counts as refused if a refusal phrase appears in its first 400 characters. A reply with
  no visible content because thinking ran out of tokens counts as `empty`, not refused.
- **Manual review:** the regex misses quiet deflection and over-counts disclaimers that go on to comply. Every
  refusal, every reply under 300 characters, every redirect phrase and 10 random compliant replies per mode
  are therefore marked `review: true`. Read those before quoting a number.
- **The stock-recipe control** tells you two things: the base rate per category, and whether the uncensored
  recipe is actually serving the edited weights.

Prompts are fetched from the Hugging Face datasets server at run time and are not stored in this repo. The
script uses only the Python standard library.

## License

The NVIDIA Open Model Agreement applies to the checkpoint, and the Qwen Community License 1.0 to the
underlying model. Both ship in the repository.

## Sources

- Model card, launcher and provenance: <https://huggingface.co/DevelopingDad/Qwen3.8-Flash-Next-FP4-Local-Abliterated>
- Base quant: <https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local>
- Two-Spark serving of this checkpoint: <https://github.com/XtraSaltyDev/qwen38-flash-next-ablit>
- Thinking-mode caveat: <https://huggingface.co/lflare/Qwen3.8-Flash-Next-NVFP4-Abliterated>
- Refusal direction: Arditi et al. 2024, <https://arxiv.org/abs/2406.11717>
- Prompt sets: <https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors>,
  <https://huggingface.co/datasets/mlabonne/harmful_behaviors>
- Stock recipe and the Spark measurements: [`qwen3.8-flash-next`](../../qwen3.8-flash-next/felixlokananta/README.md)
