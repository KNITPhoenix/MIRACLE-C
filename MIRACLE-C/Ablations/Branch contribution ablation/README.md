## Branch-wise ablation

### Ablation Study: Contribution of Individual Modalities

| Clinical | Radiology | Remark | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
|:--------:|:---------:|:------:|:---------:|:-----------------:|:-----------------:|:-----:|:-------------:|:----------:|
| ✓ | ✗ | ✓ | 76.15 | 57.94 | 71.03 | 0.0755 | 0.1708 | 0.5104 |
| ✗ | ✓ | ✓ | 77.87 | 60.75 | 74.77 | 0.1278 | 0.1723 | 0.5214 |
| ✓ | ✓ | ✗ | 81.99 | 69.16 | 81.31 | 0.0960 | 0.1617 | 0.4803 |
| ✓ | ✓ | ✓ | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |

> **✓:** Modality included; **✗:** Modality excluded.  
> **↑:** Higher is better; **↓:** Lower is better.  
> **Bold** indicates the best performance across all configurations.
