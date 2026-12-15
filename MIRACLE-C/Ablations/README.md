# MIRACLE-C ablations

Ablations address *which source or design component contributes to predictive performance* rather than automatically proving independent clinical utility.

- [`Branch contribution ablation/`](Branch%20contribution%20ablation/): clinical+radiomics, clinical+remarks, radiomics+remarks.
- [`Fixed fusion ablation/`](Fixed%20fusion%20ablation/): replaces patient adaptive gates with a fixed fusion design.
- Final Stage 3 BCE vs BCE+MMCE and the three stage trajectory are documented in `../MIRACLE_C_main_code/`.

All models must use the same patient partitions and preprocessing policy.