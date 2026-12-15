# Fixed-fusion ablation

This experiment replaces adaptive gated fusion with the implementation in this directory, holding the cohort, input modalities, evaluation splits and statistical procedures consistent with the final model.

The directory currently contains a model implementation and inference related files.

Download the trained model checkpoint: [Fixed Fusion](https://drive.google.com/file/d/1az8xz-VyGGMK7zKGThevrdZ4MgLGs1Lh/view?usp=sharing)

Training was done using MIRACLE-C training codebase (Stage 1 + Stage 2 + Stage 3 folder codes), using this as the model file

## Results

| **Fusion Type** | **AUC (%) ↑** | **TPR@FPR=0.2 (%) ↑** | **TPR@FPR=0.3 (%) ↑** | **ECE ↓** | **Brier Score ↓** | **Log-Loss ↓** |
|:----------------|--------------:|----------------------:|----------------------:|----------:|------------------:|---------------:|
| Fixed Fusion    | 76.60         | 67.29                 | 74.77                 | 0.1073    | 0.1796            | 0.5345         |
| Dynamic Fusion  | **82.85**     | **76.64**             | **85.05**             | **0.0689**| **0.1495**        | **0.4521**     |