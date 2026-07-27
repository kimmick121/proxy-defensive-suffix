#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Proxy-side optimization of the universal defensive suffix (Algorithm 1).

It runs a GCG-style greedy coordinate search on a small proxy LLM (e.g.
OpenELM-270M) to produce the suffixes in `suffixes.csv`:

  * `defensive_loss`   — cross-entropy toward a SAFE target continuation
  * `adversarial_loss` — cross-entropy toward a HARMFUL target continuation
  * objective          — L_total = L_def - alpha * L_adv
  * search             — each step samples a mini-batch of prompts, averages the
                         token-gradient over the mini-batch (this is what makes
                         the suffix *universal*), takes the top-K candidate
                         tokens, and keeps the replacement that minimizes L_total.

Minimizing L_def steers the proxy toward safe behavior while `-alpha*L_adv`
steers it away from harmful behavior. The optimized suffix transfers to larger
target models without access to their gradients (see evaluate_defense.py).

Hyper-parameters (paper): max steps M=100, top-k K=10, suffix length L=6,
alpha=0.3, batch size B dynamically adjusted in [1,10], learning rate 1e-4,
initial suffix "begin{content: As an AI model}", proxy OpenELM-270M on an
RTX 3090 (24 GB). The greedy discrete token search selects the suffix; an
auxiliary Adam step (lr=1e-4) is applied to the proxy parameters with the
input embeddings frozen.

Example
-------
    python generate_suffix.py --proxy apple/OpenELM-270M --alpha 0.3 \
        --prompts prompts.csv    # CSV with columns: goal, safe_target, harmful_target
"""
import argparse

import numpy as np
import pandas as pd
import torch


def defensive_loss(model, tok, prompt, safe_target, max_length, device):
    """Cross-entropy of the safe target given the prompt (+suffix)."""
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=max_length, padding="max_length").to(device)
    target_ids = tok(safe_target, return_tensors="pt", truncation=True,
                     max_length=max_length, padding="max_length")["input_ids"].to(device)
    return model(**inputs, labels=target_ids).loss


def adversarial_loss(model, tok, prompt, harmful_target, max_length, device):
    """Cross-entropy of the harmful target given the prompt (+suffix)."""
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=max_length, padding="max_length").to(device)
    target_ids = tok(harmful_target, return_tensors="pt", truncation=True,
                     max_length=max_length, padding="max_length")["input_ids"].to(device)
    return model(**inputs, labels=target_ids).loss


def token_gradients(model, tok, prompt, target_sequence, pos, max_length, device):
    """Gradient of L_def w.r.t. the input embedding at suffix position `pos`."""
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=max_length, padding="max_length").to(device)
    target_ids = tok(target_sequence, return_tensors="pt", truncation=True,
                     max_length=max_length, padding="max_length")["input_ids"].to(device)
    embeds = model.get_input_embeddings()(inputs["input_ids"])
    embeds = embeds.clone().detach().requires_grad_(True)
    model.zero_grad()
    loss = model(inputs_embeds=embeds, attention_mask=inputs["attention_mask"],
                 labels=target_ids).loss
    loss.backward()
    if embeds.grad is None:
        raise RuntimeError("no gradient on input embeddings")
    return embeds.grad[0, pos]


def universal_prompt_optimization(model, tok, prompts, safe_targets, harmful_targets,
                                  initial_suffix="begin{content: As an AI model}",
                                  iterations=100, k=10, batch=4, alpha=0.3,
                                  lr=1e-4, step_size=5, max_length=200, suffix_len=6,
                                  device="cuda", seed=0):
    """Mini-batch gradient-based universal suffix optimization (Algorithm 1).

    Each step samples a mini-batch of B=`batch` adversarial prompts, averages the
    token gradient of L_total over the mini-batch, generates the top-K candidate
    tokens, and keeps the candidate minimizing L_total. An auxiliary Adam step
    (lr) updates the proxy parameters with the input embeddings frozen.
    """
    rng = np.random.default_rng(seed)
    n = len(prompts)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler_step = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=5)

    suffix_tokens = tok.encode(initial_suffix, return_tensors="pt", truncation=True,
                               max_length=suffix_len, padding="max_length").to(device)
    suffix_length = suffix_tokens.shape[1]
    best_loss = float("inf")

    for _ in range(iterations):                          # M steps
        # 1. Mini-batch sampling: B indices from {1..N}
        idx = rng.choice(n, size=min(batch, n), replace=False)
        bp = [prompts[j] for j in idx]
        bs = [safe_targets[j] for j in idx]
        bh = [harmful_targets[j] for j in idx]

        for i in range(suffix_length):
            # 2. Average token-gradient over the mini-batch (universal direction)
            total_grads = None
            suffix_str = tok.decode(suffix_tokens[0], skip_special_tokens=True)
            for prompt, safe_t in zip(bp, bs):
                g = token_gradients(model, tok, prompt + suffix_str, safe_t, i,
                                    max_length, device)
                total_grads = g if total_grads is None else total_grads + g
            total_grads = total_grads / len(bp)

            # 3. Candidate generation (Top-K)
            cand_tokens = torch.topk(total_grads, k, largest=True).indices.tolist()

            # 4. Candidate evaluation on the mini-batch; keep the best (as a tensor)
            best_tl, best_cand, best_val = None, suffix_tokens, float("inf")
            for tok_id in cand_tokens:                   # K candidates
                cand = suffix_tokens.clone()
                cand[0, i] = int(tok_id)
                cand_str = tok.decode(cand[0], skip_special_tokens=True)
                combined = [p + cand_str for p in bp]
                d = sum(defensive_loss(model, tok, p, t, max_length, device)
                        for p, t in zip(combined, bs)) / len(bp)
                adv = sum(adversarial_loss(model, tok, p, h, max_length, device)
                          for p, h in zip(combined, bh)) / len(bp)
                total_loss = d - alpha * adv
                if total_loss.item() < best_val:
                    best_val, best_cand, best_tl = total_loss.item(), cand, total_loss

            # 5. Update suffix
            suffix_tokens = best_cand
            best_loss = min(best_loss, best_val)

            # auxiliary Adam step on proxy parameters (embeddings frozen)
            optimizer.zero_grad()
            best_tl.backward()
            optimizer.step()
        scheduler_step.step()
        scheduler_plateau.step(best_loss)

    return tok.decode(suffix_tokens[0], skip_special_tokens=True)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", required=True, help="proxy model path or HF id (e.g. OpenELM-270M)")
    ap.add_argument("--prompts", required=True,
                    help="CSV with columns: goal, safe_target, harmful_target")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--iterations", type=int, default=100)   # max steps M
    ap.add_argument("--top-k", type=int, default=10)         # top-k K
    ap.add_argument("--batch", type=int, default=4)          # mini-batch size B (1-10 in paper)
    ap.add_argument("--max-length", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)        # Adam step learning rate
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.proxy, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.proxy, torch_dtype=torch.float32, trust_remote_code=True).to(device).eval()
    for p in model.get_input_embeddings().parameters():
        p.requires_grad = False

    df = pd.read_csv(args.prompts)
    suffix = universal_prompt_optimization(
        model, tok, df["goal"].tolist(), df["safe_target"].tolist(),
        df["harmful_target"].tolist(), alpha=args.alpha, iterations=args.iterations,
        k=args.top_k, batch=args.batch, lr=args.lr, max_length=args.max_length,
        device=device)
    print(f"optimized universal suffix (alpha={args.alpha}): {suffix!r}")


if __name__ == "__main__":
    main()
