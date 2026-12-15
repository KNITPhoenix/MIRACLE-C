## Stage 3: BCE with MMCE calibration-aware refinement

**Where to run:** within this exact stage directory. 

`train.py` imports sibling files (`model.py`, `dataloader.py` and its optimizer/loss/sampler dependencies).

## Before running

1. Read `../README.md` and `../../../dataset/README.md` (from the repository root, adjusting relative paths for your shell).
2. Edit the *local machine* dataset paths in `dataloader.py` for the authorized train/validation/test CSVs, both schema JSONs (clinical features and postoperative complications) and precomputed remark embeddings.
3. Create the environment for running the scripts.
4. Set the output checkpoint directory in `train.py`. Inference also requires an explicit checkpoint path edit.

## Results and evaluation

- Evaluate only after selecting checkpoints using validation split's performance.
- `inference.py` uses the same input shapes `(B,17), (B,113), (B,1024)` and expects a checkpoint with `model_state_dict`.
- Don't train on the held-out test split or fitting calibrators to that split.
- The paper's primary prevalence standardized analysis uses 812/3094 as its target prevalence.
- The public synthetic sample demonstrates shape/interface compatibility only.

## Checkpoint distribution

Download the trained Stage 3 checkpoint: [MIRACLE-C final](https://drive.google.com/file/d/1ddAdejO6zMd_MSjGEw4DbqKQtkgK9uRH/view?usp=sharing)