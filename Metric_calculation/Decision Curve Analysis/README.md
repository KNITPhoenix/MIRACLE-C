## Clinical Decision Utility metrics calculation

### Overview of the files:

- dca.py: Computes DCA metrics, generates DCA metrics table and Clinical decision utility plots for different prevalence
> **Note:** Prevalence ablation on MIRACLE-C was done in this, using dca.py

### Clinical Decision Utility Performance

| Model | NB (0.1) | NB (0.2) | NB (0.3) | ΔNB (0.1) | ΔNB (0.2) | ΔNB (0.3) | NIA (0.1) | NIA (0.2) | NIA (0.3) |
|:------|---------:|---------:|---------:|----------:|----------:|----------:|----------:|----------:|----------:|
| LGBM | 0.1750 | 0.1069 | 0.0418 | -0.0055 | 0.0289 | 0.0955 | -4.95 | 11.55 | 22.28 |
| GBC | 0.1962 | 0.1352 | 0.0858 | 0.0157 | 0.0572 | 0.1395 | 14.17 | 22.87 | 32.54 |
| XGB | 0.1795 | 0.1157 | 0.0771 | -0.0010 | 0.0377 | 0.1308 | -0.87 | 15.06 | 30.51 |
| RFC | 0.1964 | 0.1251 | 0.0962 | 0.0159 | 0.0471 | 0.1498 | 14.28 | 18.82 | 34.96 |
| LR | 0.1851 | 0.1143 | 0.0327 | 0.0046 | 0.0363 | 0.0863 | 4.14 | 14.50 | 20.14 |
| MIRACLE (Original, DS) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| MIRACLE (Original, Llama) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| MIRACLE (Original, OpenBio) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| MIRACLE (Beta, DS) | 0.1906 | 0.1532 | 0.1060 | 0.0101 | 0.0752 | 0.1596 | 9.07 | 30.07 | 37.25 |
| MIRACLE (Beta, Llama) | 0.1895 | 0.1438 | 0.0990 | 0.0090 | 0.0657 | 0.1527 | 8.10 | 26.29 | 35.62 |
| MIRACLE (Beta, OpenBio) | 0.1864 | 0.1552 | 0.0986 | 0.0059 | 0.0772 | 0.1523 | 5.27 | 30.86 | 35.53 |
| MIRACLE (Platt, DS) | 0.1930 | 0.1532 | 0.1035 | 0.0125 | 0.0752 | 0.1572 | 11.27 | 30.07 | 36.68 |
| MIRACLE (Platt, Llama) | 0.1895 | 0.1478 | 0.0990 | 0.0090 | 0.0697 | 0.1527 | 8.10 | 27.88 | 35.62 |
| MIRACLE (Platt, OpenBio) | 0.1855 | 0.1572 | 0.0996 | 0.0050 | 0.0791 | 0.1532 | 4.48 | 31.66 | 35.75 |
| MIRACLE (Temp., DS) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| MIRACLE (Temp., Llama) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| MIRACLE (Temp., OpenBio) | 0.1805 | 0.0781 | -0.0537 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| **MIRACLE-C (Ours)** | **0.1969** | **0.1697** | **0.1252** | **0.0164** | **0.0916** | **0.1789** | **14.75** | **36.65** | **41.74** |

**Abbreviations:**
- **NB:** Net benefit.
- **ΔNB:** Net benefit gain relative to the Treat-All strategy.
- **NIA:** Net interventions avoided per 100 patients relative to the Treat-All strategy.
- **DS:** DeepSeek.
- **Temp.:** Temperature scaling.

Values in parentheses represent the decision probability thresholds.
Bold values indicate the best performance in each column.