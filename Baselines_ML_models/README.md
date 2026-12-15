# Conventional Machine Learning baselines

## Scripts: 
- `lr.py` (Logistic Regression)
- `rfc.py` (Random Forest Classifier)
- `gbc.py` (Gradient Boosting Classifier)
- `xgb.py` (XGBoost)
- `lgbm.py` (LightGBM)

## Inputs

The source files read three CSVs from machine specific **placeholder paths**. For now, synthetic dataset can be used to see if the conventional ML baseline scripts are working.

## Reproduction

```bash
cd Baselines_ML_models
python lr.py
python rfc.py
python gbc.py
python xgb.py
python lgbm.py
```

Here we save the predicted probabilities on test split as JSON files. The reported main paper Table 2 includes baseline AUROC, TPR@FPR, and prevalence standardized scoring metrics. Authors compute calibration and net benefit under the same target prevalence of 812/3094, using scripts in directory Metric_calculation in root directory.