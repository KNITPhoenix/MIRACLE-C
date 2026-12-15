# MIRACLE-C architecture and experiments

The [`MIRACLE_C_main_code/`](MIRACLE_C_main_code/) directory implements the three stage training and inference pathway for the fixed 17/113/1024 input configuration. 

[`Ablations/`](Ablations/) contains variants for modality contribution and fixed versus adaptive fusion. The final model uses deterministic branch encoders, adaptive sigmoid gated concatenation and no test set fitted post-hoc calibration.

The correct order is Stage 1 (BCE) → Stage 2 (partial AUROC/CVaR) → Stage 3 (BCE + MMCE). This is a **sequential checkpoint initialization pathway**. Each stage has its own `train.py`, `model.py`, `dataloader.py` and (where present) `sampler.py` / `loss.py`.

See the main code README for commands and restricted data prerequisites. Experimental tables should state whether they refer to a single fixed checkpoint or independently trained ablations. The Cross-LLM substitution experiment evaluates **one fixed final checkpoint**, not three retrained models.