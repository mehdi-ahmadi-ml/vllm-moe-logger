def main():
    from vllm import LLM, SamplingParams
    import os, json, time, random

    random.seed(1234)
    prompts = open("prompts.txt").read().split("\n\n---\n\n")

    sp = SamplingParams(temperature=0.0, max_tokens=128)

    llm = LLM(
        model="Qwen/Qwen1.5-MoE-A2.7B-Chat",
        max_model_len=512,
        enforce_eager=True,
    )

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    t1 = time.time()

    tokens_generated = sum(len(o.outputs[0].token_ids) for o in outs)

    timing_path = "timing.json"
    timing = {}
    if os.path.exists(timing_path):
        timing = json.load(open(timing_path))

    key = "log" if os.environ.get("VLLM_LOG_MOE") else "no_log"
    timing[key] = {"wall_time_sec": t1 - t0, "tokens_generated": tokens_generated}
    json.dump(timing, open(timing_path, "w"), indent=2)

    print("Finished:", key)
    print("Tokens:", tokens_generated)
    print("Time:", t1 - t0)

    # --- explicit cleanup to reduce noisy shutdown logs ---
    del llm
    import gc
    gc.collect()

    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    import time as _time
    _time.sleep(0.2)

if __name__ == "__main__":
    main()
