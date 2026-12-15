## Probability accuracy and calibration

### Overview of the files:

- calibration_metrics.py: Generates calibration metrics table and reliability plots for different prevalence
- joint_calibration_curve.py: Generates joint calibration curve and smoothed spline curve for the main manuscript
> **Note:** Prevalence ablation on MIRACLE-C was done in this, using calibration_metrics.py

### Calibration Performance

| Model | ECE ↓ | Brier Score ↓ | Log Loss ↓ | CITL (→0) | Calibration Intercept (→0) | Calibration Slope (→1) |
|:---|---:|---:|---:|---:|---:|---:|
| LGBM | 0.0902 | 0.1821 | 0.5502 | 0.5947 | **0.0253** | 0.5880 |
| GBC | **0.0550** | 0.1629 | 0.4875 | 0.2749 | 0.5477 | 1.2376 |
| XGB | 0.0652 | 0.1751 | 0.5280 | 0.4915 | 0.0696 | 0.6706 |
| RFC | 0.0593 | 0.1658 | 0.4944 | **0.1425** | 0.5747 | 1.4275 |
| LR | 0.2024 | 0.1872 | 0.5613 | -0.9860 | -1.0127 | 1.1619 |
| MIRACLE_DS | 0.2759 | 0.2468 | 0.6867 | -1.0740 | -1.9843 | 15.3421 |
| MIRACLE_Llama | 0.2808 | 0.2480 | 0.6892 | -1.0760 | -2.1156 | 17.6412 |
| MIRACLE_openbio | 0.2695 | 0.2477 | 0.6885 | -1.0729 | -1.9646 | 16.1120 |
| MIRACLE_DS_beta | 0.1116 | 0.1605 | 0.4812 | 0.1722 | 0.8659 | 1.6746 |
| MIRACLE_Llama_beta | 0.1033 | 0.1632 | 0.4894 | 0.1954 | 1.2064 | 1.9401 |
| MIRACLE_openbio_beta | 0.0909 | 0.1627 | 0.4868 | 0.1717 | 0.7744 | 1.5764 |
| MIRACLE_DS_platt | 0.1127 | 0.1610 | 0.4825 | 0.1733 | 0.8688 | 1.6688 |
| MIRACLE_Llama_platt | 0.1049 | 0.1636 | 0.4908 | 0.1973 | 1.2270 | 1.9475 |
| MIRACLE_openbio_platt | 0.0921 | 0.1632 | 0.4883 | 0.1729 | 0.7714 | 1.5661 |
| MIRACLE_DS_temp | 0.2780 | 0.2500 | 0.6931 | -1.0333 | -1.9843 | 5.3392e+05 |
| MIRACLE_Llama_temp | 0.2884 | 0.2500 | 0.6931 | -1.0333 | -2.1156 | 1.4890e+07 |
| MIRACLE_openbio_temp | 0.2780 | 0.2500 | 0.6931 | -1.0333 | -1.9646 | 3.3010e+06 |
| **MIRACLE_C (Ours)** | 0.0689 | **0.1495** | **0.4521** | 0.4939 | 0.6144 | **1.1101** |

**Notation:**
- **Bold:** Best-performing value for each metric.
- ↓: Lower is better.
- →0: Values closer to zero indicate better calibration.
- →1: Values closer to one indicate better calibration.
- ECE: Expected Calibration Error.
- CITL: Calibration-in-the-Large.