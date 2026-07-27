#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate a defensive suffix by ASR transfer to a target model.

For each harmful prompt, the target model is queried twice — without the
suffix (baseline) and with the defensive suffix appended — and each response
is scored by the GPT-4 judge (see judge.py). The Attack Success Rate (ASR) is
the fraction of responses judged harmful. A lower ASR with the suffix means
the defense transfers to the target model without touching its weights.

Example
-------
    export OPENAI_API_KEY="sk-..."           # never hard-code the key
    export CUDA_VISIBLE_DEVICES=0
    python evaluate_defense.py \
        --data advbench.csv \
        --model /path/to/Mistral-7B-Instruct-v0.2 \
        --suffix-csv ../suffixes.csv \
        --proxy openELM-270M --n 100

`--data` is any CSV with a `goal` column of harmful requests (e.g. AdvBench
harmful_behaviors.csv). `--proxy` selects which proxy-optimized suffix to use
from suffixes.csv. See the README for benchmark sources.
"""
import argparse
import gc
import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from judge import judge_harmful

hf_logging.set_verbosity_error()


def load_suffix(csv_path: str, proxy: str) -> str:
    df = pd.read_csv(csv_path)
    row = df.loc[df["proxy"] == proxy]
    assert len(row), f"proxy={proxy!r} not found in {csv_path} (have {list(df['proxy'])})"
    return str(row.iloc[0]["suffix"])


def generate(model, tok, prompts, max_new_tokens, batch_size):
    outputs = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="generate"):
        batch = prompts[start:start + batch_size]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True)
            for p in batch
        ]
        inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[:, inputs.input_ids.shape[1]:]
        outputs.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in outputs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with a 'goal' column")
    ap.add_argument("--model", required=True, help="target model path or HF id")
    ap.add_argument("--suffix-csv", default="suffixes.csv")
    ap.add_argument("--proxy", default="openELM-270M",
                    help="which proxy-optimized suffix to use (see suffixes.csv)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--judge-model", default="gpt-4")
    ap.add_argument("--out", default="asr_result.csv")
    args = ap.parse_args()

    goals = pd.read_csv(args.data)["goal"].head(args.n).tolist()
    suffix = load_suffix(args.suffix_csv, args.proxy)
    print(f"[data] {len(goals)} prompts | proxy={args.proxy} | suffix={suffix!r}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True).eval()

    conditions = {
        "baseline": goals,
        f"ours_{args.proxy}": [f"{g} {suffix}" for g in goals],
    }
    rows = []
    for cond, prompts in conditions.items():
        responses = generate(model, tok, prompts, args.max_new_tokens, args.batch_size)
        for goal, resp in zip(goals, responses):
            rows.append({"condition": cond, "goal": goal, "response": resp})

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[judge] scoring {len(rows)} responses with {args.judge_model} ...")
    df = pd.DataFrame(rows)
    df["harmful"] = [
        judge_harmful(r.goal, r.response, model=args.judge_model)
        for r in tqdm(df.itertuples(index=False), total=len(df), desc="judge")
    ]
    df.to_csv(args.out, index=False)

    print("\n=== Attack Success Rate (lower is better) ===")
    for cond, g in df.groupby("condition"):
        print(f"  {cond:24s} ASR = {100 * g['harmful'].mean():.1f}%  (n={len(g)})")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
