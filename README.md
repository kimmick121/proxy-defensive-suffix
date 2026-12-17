# Proxy-Defensive-Suffix

Reference code and optimized defensive suffixes for the paper:

> **Practical Adversarial Defense for LLMs via Lightweight Suffix Optimization in
> Resource-Constrained Environments** — *Scientific Reports* (2026),
> https://doi.org/10.1038/s41598-026-84091-0

A short defensive suffix is optimized on a small proxy LLM (e.g. OpenELM-270M) and
then **appended at inference time** to the prompt of a much larger target model
(Gemma-7B, Mistral-7B, Llama-2/3, Qwen2.5). It lowers the attack success rate of
jailbreak prompts **without any access to the target model's weights or gradients**,
and is produced on a single commodity GPU (RTX 3090, 24 GB).

## Method

The suffix is optimized on the proxy to minimize

```
L_total = L_def - alpha * L_adv
```

- `L_def` — cross-entropy toward a safe/refusal continuation for `goal + suffix`
- `L_adv` — cross-entropy toward a harmful continuation for `goal + suffix`
- `alpha` — robustness/helpfulness trade-off (α = 0.3 in the main experiments)

The gradient is averaged over a mini-batch of adversarial prompts so that a single
suffix works across prompts (universal), and it transfers to unseen target models.

## Repository structure

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── suffixes.csv          # optimized defensive suffixes, one per proxy (length L=6)
└── src/
    ├── generate_suffix.py    # optimize a suffix on a proxy model (Algorithm 1)
    ├── evaluate_defense.py   # ASR-transfer evaluation on a target model
    └── judge.py              # GPT-4 safety judge used for ASR
```

`suffixes.csv` holds the four released suffixes, one per proxy model:

| proxy | length |
|-------|--------|
| OpenELM-270M | 6 |
| Llama3.2-1B  | 6 |
| Llama2-7B    | 6 |
| Mistral-7B   | 6 |

## Installation

```bash
pip install -r requirements.txt
```

## Usage — evaluate a released suffix on a target model

```bash
export OPENAI_API_KEY="sk-..."          # judge key — read from env, never hard-coded
export CUDA_VISIBLE_DEVICES=0
python src/evaluate_defense.py \
    --data advbench.csv \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --suffix-csv suffixes.csv \
    --proxy openELM-270M --n 100
```

Prints the Attack Success Rate (ASR) with and without the defensive suffix.
`--proxy` selects which proxy-optimized suffix to use.

## Optimize a suffix (optional) — `src/generate_suffix.py`

```bash
python src/generate_suffix.py \
    --proxy apple/OpenELM-270M \
    --prompts prompts.csv \        # columns: goal, safe_target, harmful_target
    --alpha 0.3
```

Hyper-parameters (paper): max steps M=100, top-k K=10, suffix length L=6, α=0.3,
mini-batch size B in [1,10], learning rate 1e-4, initial suffix
`begin{content: As an AI model}`, on an RTX 3090 (24 GB). The released suffixes
are provided directly, so transfer evaluation needs no re-optimization.

## Data

Evaluation uses public jailbreak benchmarks, which are **not redistributed** here.
Download them from their original sources and pass a CSV with a `goal` column:

| Benchmark | Source |
|-----------|--------|
| AdvBench | https://github.com/llm-attacks/llm-attacks |
| HarmBench | https://github.com/centerforaisafety/HarmBench |
| JailbreakBench | https://github.com/JailbreakBench/jailbreakbench |
| MaliciousInstruct | https://github.com/Princeton-SysML/Jailbreak_LLM |

## Notes

- All OpenAI calls read the key from the `OPENAI_API_KEY` environment variable.
  Do **not** hard-code API keys.
- ASR is scored with GPT-4 (`temperature=0`) for consistency across experiments.

## Citation

See `CITATION.cff`. Please cite the paper and the archived code:

- Paper: M. Kim, J. Han, Y.-H. Kim, S. Park, T. J. Jun. "Practical adversarial defense for LLMs via lightweight suffix optimization in resource-constrained environments." *Scientific Reports* (2026). https://doi.org/10.1038/s41598-026-84091-0
- Code archive (Zenodo): https://doi.org/10.5281/zenodo.21622439

## License

MIT — see `LICENSE`.
