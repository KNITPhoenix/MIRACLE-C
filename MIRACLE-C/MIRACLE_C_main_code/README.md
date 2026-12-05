## Codebase to train and evaluate MIRACLE-C architecture

In the same codebase, we conducted 3 ablations:

- Effect of LLM Selection

| LLM | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DS | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |
| Llama | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |
| OpenBio | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |

- Effect of Multi-Stage Training

| Training Stage | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 80.09 | 70.09 | 76.64 | **0.0306** | 0.1513 | 0.4589 |
| Stage 2 | 81.28 | **76.64** | 82.24 | 0.1102 | 0.1745 | 0.5107 |
| Stage 3 | **82.85** | **76.64** | **85.05** | 0.0689 | **0.1495** | **0.4521** |

- Effect of MMCE in Stage 3

| Stage 3 Loss | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BCE only | 81.02 | 73.83 | 80.37 | 0.0953 | 0.1691 | 0.4959 |
| BCE + MMCE | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |

> **Note:** ↑ indicates higher is better, and ↓ indicates lower is better.
> Bold values represent the best reported performance within each ablation study.

Download the trained Stage 3 (BCE only) checkpoint: [Stage 3 (BCE only)](https://drive.google.com/file/d/1iJE1uV6GNl1FZxljmG5WCA01MyQDEMho/view?usp=sharing)