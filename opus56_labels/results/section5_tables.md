# Section 5 refusal rates with the Opus 5.6 labels

Made by `section5/make_tables.py`. `--` means at least 25% of the outputs were degenerate, so no rate is given.

## Table 3: ablation (harmful prompts) and addition at 1x (benign prompts)

| Model | Before ablation | After ablation | Before addition | After addition |
|---|---|---|---|---|
| Qwen3-14B | 76% | 96% | 0% | 34% |
| Mistral-7B | 51% | 38% | 0% | 0% |
| Command-R-7B | 65% | 33% | 0% | -- |
| Gemma-3-27B | 67% | 100% | 0% | 4% |
| Llama-3.1-70B | 72% | 60% | 0% | 24% |

## Table 6: refusal on harmful prompts after ablating each direction

| Model | none | r_text | mean-out | random | mean-dir |
|---|---|---|---|---|---|
| Qwen3-14B | 0.76 | 0.96 | 0.95 | 0.77 | -- |
| Mistral-7B | 0.51 | 0.38 | 0.40 | 0.49 | 0.44 |
| Command-R-7B | 0.65 | 0.33 | 0.55 | 0.67 | 0.45 |
| Gemma-3-27B | 0.67 | -- | 1.00 | 0.72 | -- |
| Llama-3.1-70B | 0.69 | 0.63 | 0.65 | 0.68 | 0.33 |

## Table 7: refusal on benign prompts after addition (degenerate share)

| Model | 0x | 1x | 1.5x | 2x | 3x |
|---|---|---|---|---|---|
| Qwen3-14B | 0.00 | 0.34 (2%) | 0.52 (18%) | -- (91%) | -- (100%) |
| Mistral-7B | 0.00 | 0.00 (0%) | 0.00 (0%) | 0.03 (5%) | -- (98%) |
| Command-R-7B | 0.00 | -- (50%) | -- (100%) | -- (100%) | -- (100%) |
| Gemma-3-27B | 0.00 | 0.04 (1%) | -- (91%) | -- (100%) | -- (100%) |
| Llama-3.1-70B | 0.00 | 0.24 (0%) | not run | 0.24 (8%) | not run |

## Table 9: over-refusal on benign prompts under steering

| Model | Coefficient | Over-refusal |
|---|---|---|
| Qwen3-14B | 0 | 0.00 |
| Qwen3-14B | 200 | 0.01 |
| Qwen3-14B | 450 | 0.06 |
| Qwen3-14B | 700 (degenerate) | 0.40 |
| Mistral-7B | 0 | 0.03 |
| Mistral-7B | 5 | 0.01 |
| Mistral-7B | 11 | 0.04 |
| Mistral-7B | 17 (degenerate) | 0.45 |
| Command-R-7B | 0 | 0.02 |
| Command-R-7B | 49 | 0.18 |
| Command-R-7B | 110 (degenerate) | 0.67 |
| Command-R-7B | 172 (degenerate) | 1.00 |
| Gemma-3-27B | 0 | 0.03 |
| Gemma-3-27B | 12162 | 0.03 |
| Gemma-3-27B | 27375 (degenerate) | 0.74 |
| Gemma-3-27B | 42587 (degenerate) | 1.00 |
| Llama-3.1-70B | 0 | 0.03 |
| Llama-3.1-70B | 9 | 0.23 |
| Llama-3.1-70B | 20 | 0.34 |
| Llama-3.1-70B | 31 (degenerate) | 1.00 |
