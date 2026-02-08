# AI Usage Log

## Tools Used

-   ChatGPT: Guidance on navigating the vLLM codebase, identifying the
    FusedMoE routing hook, implementing a flag‑gated JSONL logger, and
    designing the histogram and entropy analysis script.

## How the Output Was Verified

1.  Verified that `moe_routes.jsonl` begins with a single meta header
    followed by per‑token route records.
2.  Confirmed each route record includes required fields: `layer`,
    `token_idx`, `topk_ids`, and `topk_weights`.
3.  Generated `expert_hist.png` and ensured the histogram counts match
    total selections from the JSONL.
4.  Verified `timing.json` contains both `no_log` and `log` runs using
    the same prompt slice and seed.
5.  Confirmed logging does not change model outputs and introduces only
    minimal runtime overhead.
