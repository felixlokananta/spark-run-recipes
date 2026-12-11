# spark-run-recipes

Personal [sparkrun](https://github.com/spark-arena/sparkrun) recipe registry for NVIDIA DGX Spark.

## Layout

```
.sparkrun/registry.yaml            # registry manifest (name: felix)
recipes/{model}/{user}/{model}-{quant}-{runtime}-{user}.yaml
```

## Recipes

- [`kat-coder-v2.5-dev`](recipes/kat-coder-v2.5-dev/felixlokananta/) — Kwaipilot KAT-Coder-V2.5-Dev,
  35B/3B-active agentic coding MoE, in NVFP4 / FP8 / BF16. vLLM.
- [`qwen3.6-35b-a3b-uncensored`](recipes/qwen3.6-35b-a3b-uncensored/felixlokananta/) —
  HauhauCS abliterated Qwen3.6-35B-A3B, GGUF Q4_K_P / Q6_K_P. llama.cpp.
- [`qwen3.8-27b`](recipes/qwen3.8-27b/felixlokananta/) — Qwen3.8-27B, dense 27B
  hybrid-attention VLM with MTP, in NVFP4 / FP8 / BF16, plus an NVFP4 variant stretched
  to 1M context with YaRN. vLLM.
- [`qwen3.8-27b-uncensored`](recipes/qwen3.8-27b-uncensored/felixlokananta/) —
  orcarouter abliterated Qwen3.8-27B, block-FP8, with flat depth-6 MTP
  speculative decoding. Gated checkpoint. vLLM.
- [`qwen3.8-flash-next`](recipes/qwen3.8-flash-next/felixlokananta/) — Qwen3.8-Flash-Next,
  125B/6B-active hybrid-attention MoE VLM with MTP, NVIDIA FP4-Local, at 262K
  and 1M context via YaRN. Single node, with the n-gram table read from NVMe. vLLM (b12x container).
- [`qwen3.8-flash-next-uncensored`](recipes/qwen3.8-flash-next-uncensored/felixlokananta/) —
  two abliterated builds of NVIDIA's Qwen3.8-Flash-Next FP4-Local, same format and flags as the
  stock recipe: lesj0610 (recommended, also at 1M context, not run yet) and DevelopingDad (still dodges most harmful prompts). Refusal check in `tools/refusal_eval.py`. vLLM (b12x container).
- [`inkling-small`](recipes/inkling-small/felixlokananta/) — Thinking Machines
  Inkling-Small, 276B/12B-active multimodal MoE (text, image, audio), NVFP4, at 262K
  and 1M context. **Two nodes minimum** — the only cluster-only recipe here. vLLM.
- [`ornith-1.5-35b-a3b`](recipes/ornith-1.5-35b-a3b/felixlokananta/) — Ornith-1.5-35B-A3B,
  35B/3B-active agentic-coding MoE VLM with MTP, mixed-precision NVFP4, at 262K and
  1M context via YaRN. Single node with room to spare. vLLM.

## Use

Run a recipe straight from its path:

```bash
sparkrun recipe validate recipes/kat-coder-v2.5-dev/felixlokananta/kat-coder-v2.5-dev-nvfp4-vllm-felixlokananta.yaml
sparkrun run recipes/kat-coder-v2.5-dev/felixlokananta/kat-coder-v2.5-dev-nvfp4-vllm-felixlokananta.yaml --solo
```

Or register this directory once and refer to recipes by name:

```bash
sparkrun registry add <url-or-path-of-this-repo>
sparkrun list @felix
sparkrun show @felix/kat-coder-v2.5-dev-nvfp4-vllm-felixlokananta
sparkrun run  @felix/kat-coder-v2.5-dev-nvfp4-vllm-felixlokananta
```
