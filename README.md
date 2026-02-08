# vLLM MoE Expert Routing Logger

## Overview

This project adds a **flag-gated routing logger** to the vLLM FusedMoE
implementation.\
The logger records, for each processed token, the selected experts
(`topk_ids`) and routing weights (`topk_weights`) for a configurable MoE
layer.

The goal is to measure expert utilization and visualize the routing
distribution using a histogram and entropy metric.

The modification does **not change default behavior** when logging is
disabled.

## Hook Location (Minimal Patch)

The logger is inserted immediately after expert selection:

    topk_weights, topk_ids = self.router.select_experts(...)

File modified:

    vllm/model_executor/layers/fused_moe/layer.py

New file:

    vllm/model_executor/layers/fused_moe/moe_route_logger.py

The patch is provided as:

    moe_logging_patch.diff

## Logging Control

Logging is enabled only when the environment variable is set:

    export VLLM_LOG_MOE=/path/to/moe_routes.jsonl
    export VLLM_LOG_MOE_LAYER=0
    export VLLM_LOG_MOE_MODEL_ID="Qwen/Qwen1.5-MoE-A2.7B-Chat"
    export VLLM_LOG_MOE_SEED=1234

If unset, vLLM runs normally with **zero behavior change**.

## Dataset

We use the GSM8K test split (first 25 prompts):

    python make_prompts.py

Generation parameters: - temperature = 0.0 - max_new_tokens = 128 - seed
= 1234

Model:

    Qwen/Qwen1.5-MoE-A2.7B-Chat

## Reproduction Steps

### 1) Generate prompts

    python make_prompts.py

### 2) Baseline run (no logging)

    unset VLLM_LOG_MOE
    python run_generate.py

### 3) Logging run

    export VLLM_LOG_MOE=$PWD/moe_routes.jsonl
    export VLLM_LOG_MOE_LAYER=0
    export VLLM_LOG_MOE_MODEL_ID="Qwen/Qwen1.5-MoE-A2.7B-Chat"
    export VLLM_LOG_MOE_SEED=1234
    python run_generate.py

### 4) Plot expert usage

    python plot_expert_hist.py

## Output Files

-   `moe_routes.jsonl` --- per-token routing log
-   `expert_hist.png` --- expert usage histogram
-   `timing.json` --- runtime overhead measurement
-   `moe_logging_patch.diff` --- vLLM modification patch

## Results (Layer 0)

Top-3 experts: (58, 53235), (7, 53158), (43, 53100)

Entropy: 2.34 nats

### Interpretation

The routing distribution is highly skewed: a small subset of experts
dominates token processing.\
This indicates specialization behavior typical of sparse MoE models.

Because vLLM uses continuous batching, `req_id` and `token_idx`
represent flattened token processing order rather than original prompt
positions, which does not affect routing distribution analysis.

## Performance Overhead

  Mode     Time (s)   Tokens
  -------- ---------- --------
  no_log   3.268      2814
  log      3.369      2814

Logging overhead ≈ **3.1%**

## Notes

The logger writes a JSONL header followed by per-token records matching
the assignment schema:

    {"type":"meta",...}
    {"type":"route",...}

## Expert Usage Histogram
![MoE Histogram](expert_hist.png)
