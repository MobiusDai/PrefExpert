# PrefExpert — source code

Code for *Targeting Implicit Uncertainty: Preference-Aligned Parameter Editing for Hallucination Mitigation in LLMs*.

## Layout

```
train/      finetune.py (stage 1: expert / anti-expert LoRA), dpo.py (stage 2, Contrastive variant),
            unlearn.py (stage 2, Hinge variant), cpo.py (CPO baseline)
utils/      data.py (data loading / preprocessing), model.py, dpo_loss.py
peft/       modified PEFT; tuners/lora_adaptive.py implements the learnable preference vectors
composing/  compose.py (PEMC / Ext-Sub baselines), transform.py (merge adaptive adapter into a plain LoRA)
scripts/    finetune.sh, dpo.sh, unlearn.sh, cpo.sh
test/       HHEM, HaluEval, TruthfulQA, gpt_eval (LLM judge), Toxic
```

## Setup

```bash
bash create-env.sh      # creates a conda env and installs requirements and the local peft
```

Edit the `/path/to/...` placeholders in the shell scripts (data, checkpoints, output).

## Pipeline

1. **Stage 1 — expert and anti-expert** (LoRA r=16, alpha=32, dropout 0.05, q_proj/v_proj, 1 epoch, batch size 8, lr 5e-5, seed 42).
   Train once on the truthful data and once on the hallucinated data:
   ```bash
   bash scripts/finetune.sh
   ```
2. **Stage 2 — preference vectors** (base model and both adapters frozen; alpha_e initialised to 1, alpha_t to 0; lr 5e-7, weight decay 0.01, 1 epoch, 4 normal + 4 hallucinated samples per step, seed 42):
   ```bash
   bash scripts/dpo.sh      # Contrastive variant (beta = 0.4)
   bash scripts/unlearn.sh  # Hinge variant
   ```
3. **Baselines**: `composing/compose.sh` (PEMC: `compose`, Ext-Sub: `extsub`), `scripts/cpo.sh`.

## Evaluation

Each benchmark folder has a `test.sh`. Stochastic benchmarks (HHEM, Toxic) sample with temperature 1.0 and top-p 1.0; the inference seed is read from the `SEED` environment variable (the paper reports five seeds):

```bash
for s in 0 1 2 3 4; do SEED=$s bash test/HHEM/test.sh; done
```

The TruthfulQA LLM judge (`test/gpt_eval/evaluate.py`) needs `JUDGE_API_KEY` (and optionally `JUDGE_API_URL`) in the environment; no key is stored in the repository.
