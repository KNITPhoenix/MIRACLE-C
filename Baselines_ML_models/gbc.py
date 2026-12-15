import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

def tpr_at_fpr(fpr, tpr, target_fpr):
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))

if __name__ == "__main__":
    with open("Path JSON file for clinical features in dataset directory", "r") as js:
            clinical_feat = json.load(js)['clinical_features']
    with open("Path JSON file for radiomic features in dataset directory", "r") as js:
        radiomic_feat = json.load(js)['radiomics_features']
    clinical_feat.extend(radiomic_feat)
    train_df = pd.read_csv("Path to train clinical data CSV")
    val_df   = pd.read_csv("Path to validation clinical data CSV")
    test_df  = pd.read_csv("Path to test clinical data CSV")

    X_train = train_df[clinical_feat]
    y_train = train_df["Target"]
    X_val   = val_df[clinical_feat]
    y_val   = val_df["Target"]
    X_test  = test_df[clinical_feat]
    y_test  = test_df["Target"]

    gbc = GradientBoostingClassifier(n_estimators=100, 
                                    learning_rate=0.1, 
                                    max_depth=3,    
                                    random_state=42)
    gbc.fit(X_train, y_train)

    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = gbc.predict_proba(X_val)[:, 1].tolist()
    prob_dict['y_val']       = y_val.tolist()
    with open("Path to save validation probabilities", "w") as js:
        json.dump(prob_dict, js, indent = 4)

    y_pred_proba                = gbc.predict_proba(X_test)[:, 1]
    fpr, tpr, roc_thresholds    = roc_curve(y_test, y_pred_proba)
    auc_value                   = roc_auc_score(y_test, y_pred_proba)
    tar_at_far_103              = tpr_at_fpr(fpr, tpr, 0.3)
    tar_at_far_102              = tpr_at_fpr(fpr, tpr, 0.2)

    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = gbc.predict_proba(X_test)[:, 1]
    prob_dict['y_test']       = y_test.tolist()
    with open("Path to save test probabilities", "w") as js:
        json.dump(prob_dict, js, indent = 4)

    print(f"AUC value: {auc_value}")
    print(f"TAR@FAR=0.3: {tar_at_far_103}")
    print(f"TAR@FAR=0.2: {tar_at_far_102}")