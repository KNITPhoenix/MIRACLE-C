import warnings
import json
from tqdm import tqdm
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve

def load_prob_gt_label(path_to_probs):
    with open(path_to_probs, "r") as js:
        paths = json.load(js)
    pred_prob_lst, gt_prob_lst, labels = list(), list(), list()
    for key in paths['models']:
        with open(paths['models'][key], "r") as js:
            predictions = json.load(js)
        pred_prob_lst.append(predictions['y_pred_proba'])
        gt_prob_lst.append(predictions['y_test'])
        labels.append(key)
    return pred_prob_lst, gt_prob_lst, labels

# Deterministic metrics 95% CI calculation
def bootstrap_auc_ci(gt_prob_lst, pred_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    bootstrap_auc_dict = dict()
    for y_true, y_prob, lab in zip(gt_prob_lst, pred_prob_lst, labels):
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        rng    = np.random.default_rng(random_state)
        n      = len(y_true)
        aucs   = list()
        for _ in range(n_bootstrap):
            idx         = rng.integers(0, n, n)
            y_true_boot = y_true[idx]
            y_prob_boot = y_prob[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            auc = roc_auc_score(y_true_boot, y_prob_boot)
            aucs.append(auc)
        aucs                    = np.array(aucs)
        original_auc            = roc_auc_score(y_true, y_prob)
        lower                   = np.percentile(aucs, (1 - alpha) / 2 * 100)
        upper                   = np.percentile(aucs, (1 + alpha) / 2 * 100)
        bootstrap_auc_dict[lab] = {"original_auc": original_auc,
                                    "bootstrap interval": f"{[round(lower, 4), round(upper, 4)]}",
                                    "ci_lower": lower,
                                    "ci_upper": upper,
                                    "difference": round(upper, 4) - round(lower, 4)}
    return bootstrap_auc_dict

def tpr_at_target_fpr(y_true, y_prob, target_fpr=0.2):
    fpr, tpr, _   = roc_curve(y_true, y_prob)
    upper_fpr_idx = min(i for i, val in enumerate(fpr) if val >= target_fpr)
    tpr_at_fpr    = tpr[upper_fpr_idx]
    return tpr_at_fpr

def bootstrap_tpr_at_fpr_ci(gt_prob_lst, pred_prob_lst, labels, target_fpr, n_bootstrap=2000, alpha=0.95, random_state=42):
    bootstrap_tpr_at_fpr_dict = dict()
    for y_true, y_prob, lab in zip(gt_prob_lst, pred_prob_lst, labels):
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        rng    = np.random.default_rng(random_state)
        n      = len(y_true)
        tprs   = list()
        for _ in range(n_bootstrap):
            idx         = rng.integers(0, n, n)
            y_true_boot = y_true[idx]
            y_prob_boot = y_prob[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            tpr_val = tpr_at_target_fpr(y_true_boot, y_prob_boot, target_fpr=target_fpr)
            tprs.append(tpr_val)
        tprs                           = np.array(tprs)
        original_tpr                   = tpr_at_target_fpr(y_true, y_prob, target_fpr=target_fpr)
        lower                          = np.percentile(tprs, (1 - alpha) / 2 * 100)
        upper                          = np.percentile(tprs, (1 + alpha) / 2 * 100)
        bootstrap_tpr_at_fpr_dict[lab] = {"original_tpr": original_tpr,
                                        "bootstrap interval": f"{[round(lower, 4), round(upper, 4)]}",
                                        "ci_lower": lower,
                                        "ci_upper": upper,
                                        "difference": round(upper, 4) - round(lower, 4)}
    return bootstrap_tpr_at_fpr_dict

def paired_bootstrap_tpr(gt_prob_lst, pred_prob_lst, labels, target_fpr, n_bootstrap=2000, alpha=0.95, random_state=42):
    label_1    = "MIRACLE_C"
    return_lst = list()
    for label_2 in labels:
        y_true     = gt_prob_lst[labels.index(label_1)]
        y_prob_A   = pred_prob_lst[labels.index(label_1)]
        y_prob_B   = pred_prob_lst[labels.index(label_2)]
        rng        = np.random.default_rng(random_state)
        n          = len(y_true)
        boot_diffs = list()
        tpr_A         = tpr_at_target_fpr(y_true, y_prob_A, target_fpr)
        tpr_B         = tpr_at_target_fpr(y_true, y_prob_B, target_fpr)
        original_diff = tpr_A - tpr_B
        y_true        = np.asarray(y_true)
        y_prob_A      = np.asarray(y_prob_A)
        y_prob_B      = np.asarray(y_prob_B)
        for _ in range(n_bootstrap):
            idx           = rng.integers(0, n, n)
            y_true_boot   = y_true[idx]
            y_prob_A_boot = y_prob_A[idx]
            y_prob_B_boot = y_prob_B[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            tpr_A_boot = tpr_at_target_fpr(y_true_boot, y_prob_A_boot, target_fpr)
            tpr_B_boot = tpr_at_target_fpr(y_true_boot, y_prob_B_boot, target_fpr)
            boot_diffs.append(tpr_A_boot - tpr_B_boot)
        boot_diffs = np.array(boot_diffs)
        lower      = np.percentile(boot_diffs, (1 - alpha) / 2 * 100)
        upper      = np.percentile(boot_diffs, (1 + alpha) / 2 * 100)
        return_lst.append({"Model": label_2, "original_diff": original_diff,
                            "bootstrap interval": f"{round(original_diff, 4)}{[round(lower, 4), round(upper, 4)]}",
                            "ci_lower": lower,
                            "ci_upper": upper})
    return return_lst

def paired_bootstrap_auc(gt_prob_lst, pred_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    label_1    = "MIRACLE_C"
    return_lst = list()
    for label_2 in labels:
        y_true     = gt_prob_lst[labels.index(label_1)]
        y_prob_A   = pred_prob_lst[labels.index(label_1)]
        y_prob_B   = pred_prob_lst[labels.index(label_2)]
        rng        = np.random.default_rng(random_state)
        n          = len(y_true)
        boot_diffs = list()
        auc_A      = roc_auc_score(y_true, y_prob_A)
        auc_B         = roc_auc_score(y_true, y_prob_B)
        original_diff = auc_A - auc_B
        y_true        = np.asarray(y_true)
        y_prob_A      = np.asarray(y_prob_A)
        y_prob_B      = np.asarray(y_prob_B)
        for _ in range(n_bootstrap):
            idx           = rng.integers(0, n, n)
            y_true_boot   = y_true[idx]
            y_prob_A_boot = y_prob_A[idx]
            y_prob_B_boot = y_prob_B[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            auc_A_boot = roc_auc_score(y_true_boot, y_prob_A_boot)
            auc_B_boot = roc_auc_score(y_true_boot, y_prob_B_boot)
            boot_diffs.append(auc_A_boot - auc_B_boot)
        boot_diffs = np.array(boot_diffs)
        lower      = np.percentile(boot_diffs, (1 - alpha) / 2 * 100)
        upper      = np.percentile(boot_diffs, (1 + alpha) / 2 * 100)
        return_lst.append({"Model": label_2, "original_diff": original_diff,
                            "bootstrap interval": f"{round(original_diff, 4)}{[round(lower, 4), round(upper, 4)]}",
                            "ci_lower": lower,
                            "ci_upper": upper})
    return return_lst

# Calibration metrics 95% CI calculation
def prevalence_weights(y_true, target_prevalence=812/3094, normalize=True):  # prevelance weights
    y                 = np.asarray(y_true).reshape(-1).astype(float)
    sample_prevalence = y.mean()
    w_pos             = (target_prevalence / sample_prevalence)
    w_neg             = ((1.0 - target_prevalence) / (1.0 - sample_prevalence))
    weights           = np.where(y == 1, w_pos, w_neg).astype(float)
    return weights

def weighted_brier(y_true, y_prob, weights):  # weighted brier score
    y = np.asarray(y_true).reshape(-1).astype(float)
    p = np.asarray(y_prob).reshape(-1).astype(float)
    w = np.asarray(weights).reshape(-1)
    return np.average((p - y) ** 2, weights=w)

def weighted_nll(y_true, y_prob, weights, eps=1e-7):  # weighted log loss
    y    = np.asarray(y_true).reshape(-1).astype(float)
    p    = np.clip(np.asarray(y_prob).reshape(-1).astype(float), eps, 1.0 - eps)
    w    = np.asarray(weights).reshape(-1)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return np.average(loss, weights=w)

def calibration_regression(y, p, weights):
    y = np.asarray(y, dtype=float).ravel()
    p = np.clip(np.asarray(p, dtype=float).ravel(), 1e-7, 1 - 1e-7)
    w = np.asarray(weights, dtype=float).ravel()
    lp = np.log(p / (1 - p))

    if np.unique(y).size != 2:
        raise ValueError("Both outcome classes are required.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Calibration-in-the-large: slope fixed at 1
        citl_fit = sm.GLM(
            y,
            np.ones((len(y), 1)),
            family=sm.families.Binomial(),
            offset=lp,
            freq_weights=w
        ).fit(maxiter=100)

        # Joint intercept and slope
        X = np.column_stack([np.ones(len(y)), lp])
        joint_fit = sm.GLM(
            y, X,
            family=sm.families.Binomial(),
            freq_weights=w
        ).fit(maxiter=100)

    if not (citl_fit.converged and joint_fit.converged):
        raise RuntimeError("Calibration regression did not converge.")

    result = {"CITL": float(citl_fit.params[0]),
        "Calibration intercept": float(joint_fit.params[0]),
        "calibration_slope": float(joint_fit.params[1])}

    if not np.all(np.isfinite(list(result.values()))):
        raise RuntimeError("Non-finite calibration estimate.")

    return result

def weighted_reliability_table(y_true, y_prob, target_prevalence=812/3094, n_bins=5):
    y            = np.asarray(y_true).reshape(-1).astype(float)
    p            = np.asarray(y_prob).reshape(-1).astype(float)
    weights      = prevalence_weights(y, target_prevalence)
    order        = np.argsort(p)
    bins         = np.array_split(order, n_bins)
    total_weight = weights.sum()
    rows         = list()
    for b, idx in enumerate(bins):
        if len(idx) == 0:
            continue
        wb              = weights[idx]
        bin_weight      = wb.sum()
        mean_prediction = np.average(p[idx], weights=wb)
        observed_rate   = np.average(y[idx], weights=wb)
        population_mass = (bin_weight / total_weight)
        gap             = abs(observed_rate - mean_prediction)
        rows.append({"bin":                       b + 1,
                    "raw_n":                      len(idx),
                    "population_mass":            population_mass,
                    "mean_predicted_probability": mean_prediction,
                    "observed_event_rate":        observed_rate,
                    "absolute_gap":               gap,
                    "ece_contribution":           population_mass * gap})
    table        = pd.DataFrame(rows)
    weighted_ece = table["ece_contribution"].sum()
    return table, weighted_ece

def bootstrap_calibration_metrics(gt_prob_lst, pred_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    bootstrap_calibration = list()
    for y_true, y_prob, lab in zip(gt_prob_lst, pred_prob_lst, labels):
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        rng    = np.random.default_rng(random_state)
        n      = len(y_true)
        brier, logloss, cali_slope, ece_lst, citl_lst = list(), list(), list(), list(), list()
        for _ in range(n_bootstrap):
            positive_idx = np.flatnonzero(y_true == 1)
            negative_idx = np.flatnonzero(y_true == 0)

            idx_pos = rng.choice(positive_idx, size=len(positive_idx), replace=True)
            idx_neg = rng.choice(negative_idx, size=len(negative_idx), replace=True)

            idx = np.concatenate([idx_pos, idx_neg])

            y_true_boot = y_true[idx]
            y_prob_boot = y_prob[idx]
            weights     = prevalence_weights(y_true_boot)
            if len(np.unique(y_true_boot)) < 2:
                continue
            cal = calibration_regression(y_true_boot, y_prob_boot, weights)

            _, ece = weighted_reliability_table(y_true_boot, y_prob_boot, target_prevalence=812/3094, n_bins=5)
            brier.append(weighted_brier(y_true_boot, y_prob_boot, weights))
            logloss.append(weighted_nll(y_true_boot, y_prob_boot, weights))
            cali_slope.append(cal['calibration_slope'])
            ece_lst.append(ece)
            citl_lst.append(cal['CITL'])
        brier                   = np.array(brier)
        logloss                 = np.array(logloss)
        cali_slope              = np.array(cali_slope)
        ece_lst                 = np.array(ece_lst)
        citl_lst                = np.array(citl_lst)

        original_weights        = prevalence_weights(y_true)
        orig_cal                = calibration_regression(y_true, y_prob, original_weights)
        original_brier          = weighted_brier(y_true, y_prob, original_weights)
        original_log_lss        = weighted_nll(y_true, y_prob, original_weights)
        original_cali_slop      = orig_cal['calibration_slope']
        _, original_ece         = weighted_reliability_table(y_true, y_prob, target_prevalence=812/3094, n_bins=5)
        original_citl           = orig_cal['CITL']

        bootstrap_calibration.append({"Model": lab, "Brier bootstrap interval": f"{[round(np.percentile(brier, (1 - alpha) / 2 * 100), 4), round(np.percentile(brier, (1 + alpha) / 2 * 100), 4)]}",
                                    "brier_difference": round(np.percentile(brier, (1 + alpha) / 2 * 100), 4) - round(np.percentile(brier, (1 - alpha) / 2 * 100), 4),
                                    "Logloss bootstrap interval": f"{[round(np.percentile(logloss, (1 - alpha) / 2 * 100), 4), round(np.percentile(logloss, (1 + alpha) / 2 * 100), 4)]}",
                                    "logloss_difference": round(np.percentile(logloss, (1 + alpha) / 2 * 100), 4) - round(np.percentile(logloss, (1 - alpha) / 2 * 100), 4),
                                    "ECE": f"{[round(np.percentile(ece_lst, (1 - alpha) / 2 * 100), 4), round(np.percentile(ece_lst, (1 + alpha) / 2 * 100), 4)]}",
                                    "ece_difference": round(np.percentile(ece_lst, (1 + alpha) / 2 * 100), 4) - round(np.percentile(ece_lst, (1 - alpha) / 2 * 100), 4),
                                    "Cali Slope bootstrap interval": f"{[round(np.percentile(cali_slope, (1 - alpha) / 2 * 100), 4), round(np.percentile(cali_slope, (1 + alpha) / 2 * 100), 4)]}",
                                    "cali_slope_difference": round(np.percentile(cali_slope, (1 + alpha) / 2 * 100), 4) - round(np.percentile(cali_slope, (1 - alpha) / 2 * 100), 4),
                                    "CITL bootstrap interval": f"{[round(np.percentile(citl_lst, (1 - alpha) / 2 * 100), 4), round(np.percentile(citl_lst, (1 + alpha) / 2 * 100), 4)]}",
                                    "citl_slope_difference": round(np.percentile(citl_lst, (1 + alpha) / 2 * 100), 4) - round(np.percentile(citl_lst, (1 - alpha) / 2 * 100), 4)})
    return bootstrap_calibration

def paired_bootstrap_calibration(gt_prob_lst, pred_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    label_1    = "MIRACLE_C"
    return_lst = list()
    for label_2 in labels:
        y_true     = gt_prob_lst[labels.index(label_1)]
        y_prob_A   = pred_prob_lst[labels.index(label_1)]
        y_prob_B   = pred_prob_lst[labels.index(label_2)]
        rng        = np.random.default_rng(random_state)
        n          = len(y_true)

        weights    = prevalence_weights(y_true)

        original_cal_a       = calibration_regression(y_true, y_prob_A, weights)
        original_brier_a     = weighted_brier(y_true, y_prob_A, weights)
        original_log_lss_a   = weighted_nll(y_true, y_prob_A, weights)
        original_cali_slop_a = original_cal_a['calibration_slope']
        _, original_ece_a    = weighted_reliability_table(y_true, y_prob_A, target_prevalence=812/3094, n_bins=5)
        original_citl_a      = original_cal_a['CITL']

        original_cal_b       = calibration_regression(y_true, y_prob_B, weights)
        original_brier_b     = weighted_brier(y_true, y_prob_B, weights)
        original_log_lss_b   = weighted_nll(y_true, y_prob_B, weights)
        original_cali_slop_b = original_cal_b['calibration_slope']
        _, original_ece_b    = weighted_reliability_table(y_true, y_prob_B, target_prevalence=812/3094, n_bins=5)
        original_citl_b      = original_cal_b['CITL']

        original_diff_brier  = original_brier_a - original_brier_b
        original_diff_logls  = original_log_lss_a - original_log_lss_b
        original_diff_calisl = original_cali_slop_a - original_cali_slop_b
        original_diff_ece    = original_ece_a - original_ece_b
        original_diff_citl   = original_citl_a - original_citl_b

        y_true        = np.asarray(y_true)
        y_prob_A      = np.asarray(y_prob_A)
        y_prob_B      = np.asarray(y_prob_B)
        brier_boot_di = list()
        logls_boot_di = list()
        calsl_boot_di = list()
        ece_boot_di   = list()
        citl_boot_di  = list()
        for _ in range(n_bootstrap):
            positive_idx = np.flatnonzero(y_true == 1)
            negative_idx = np.flatnonzero(y_true == 0)

            idx_pos = rng.choice(positive_idx, size=len(positive_idx), replace=True)
            idx_neg = rng.choice(negative_idx, size=len(negative_idx), replace=True)

            idx = np.concatenate([idx_pos, idx_neg])
            
            y_true_boot   = y_true[idx]
            y_prob_A_boot = y_prob_A[idx]
            y_prob_B_boot = y_prob_B[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            boot_weights  = prevalence_weights(y_true_boot)
            
            cal_a_boot    = calibration_regression(y_true_boot, y_prob_A_boot, boot_weights)
            brier_a_boot  = weighted_brier(y_true_boot, y_prob_A_boot, boot_weights)
            logls_a_boot  = weighted_nll(y_true_boot, y_prob_A_boot, boot_weights)
            calsl_a_boot  = cal_a_boot['calibration_slope']
            _, ece_a_boot = weighted_reliability_table(y_true_boot, y_prob_A_boot, target_prevalence=812/3094, n_bins=5)
            citl_a_boot   = cal_a_boot['CITL']

            cal_b_boot    = calibration_regression(y_true_boot, y_prob_B_boot, boot_weights)
            brier_b_boot  = weighted_brier(y_true_boot, y_prob_B_boot, boot_weights)
            logls_b_boot  = weighted_nll(y_true_boot, y_prob_B_boot, boot_weights)
            calsl_b_boot  = cal_b_boot['calibration_slope']
            _, ece_b_boot = weighted_reliability_table(y_true_boot, y_prob_B_boot, target_prevalence=812/3094, n_bins=5)
            citl_b_boot   = cal_b_boot['CITL']

            brier_boot_di.append(brier_a_boot - brier_b_boot)
            logls_boot_di.append(logls_a_boot - logls_b_boot)
            calsl_boot_di.append(calsl_a_boot - calsl_b_boot)
            ece_boot_di.append(ece_a_boot - ece_b_boot)
            citl_boot_di.append(citl_a_boot - citl_b_boot)
        
        brier_boot_di = np.array(brier_boot_di)
        logls_boot_di = np.array(logls_boot_di)
        calsl_boot_di = np.array(calsl_boot_di)
        ece_boot_di   = np.array(ece_boot_di)
        citl_boot_di  = np.array(citl_boot_di)

        return_lst.append({"Model": label_2,
                        "Brier_bootstrap_interval": f"{round(original_diff_brier, 4)}{[round(np.percentile(brier_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(brier_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "logls_bootstrap_interval": f"{round(original_diff_logls, 4)}{[round(np.percentile(logls_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(logls_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "ece_bootstrap_interval": f"{round(original_diff_ece, 4)}{[round(np.percentile(ece_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(ece_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "calisl_bootstrap_interval": f"{round(original_diff_calisl, 4)}{[round(np.percentile(calsl_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(calsl_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "citl_bootstrap_interval": f"{round(original_diff_citl, 4)}{[round(np.percentile(citl_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(citl_boot_di, (1 + alpha) / 2 * 100), 4)]}"})
    return return_lst

# DCA metrics 95% CI calculation
def dca_net_benefit(y_true, y_prob, threshold, target_prevalence=812/3094):
    y                   = np.asarray(y_true).reshape(-1).astype(int)
    p                   = np.asarray(y_prob).reshape(-1).astype(float)
    prediction_positive = p >= threshold
    positives           = y == 1
    negatives           = y == 0
    n_pos               = positives.sum()
    n_neg               = negatives.sum()
    tp                  = np.sum(prediction_positive & positives)
    fp                  = np.sum(prediction_positive & negatives)
    sensitivity         = tp / n_pos
    fpr                 = fp / n_neg
    specificity         = 1.0 - fpr
    threshold_odds      = threshold / (1.0 - threshold)
    nb                  = target_prevalence * sensitivity - (1.0 - target_prevalence) * fpr * threshold_odds
    standardized_nb     = nb / target_prevalence
    return {"threshold":            threshold,
            "sensitivity":              sensitivity,
            "specificity":              specificity,
            "FPR":                      fpr,
            "net_benefit":              nb,
            "standardized_net_benefit": standardized_nb}

def nb_bootstrap(pred_prob_lst, gt_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    bootstrap_nb_df = list()
    for y_true, y_prob, lab in zip(gt_prob_lst, pred_prob_lst, labels):
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        rng    = np.random.default_rng(random_state)
        n      = len(y_true)
        nb_lst = list()
        bootstrap_nb1, bootstrap_nb2, bootstrap_nb3 = list(), list(), list()
        for _ in range(n_bootstrap):
            positive_idx = np.flatnonzero(y_true == 1)
            negative_idx = np.flatnonzero(y_true == 0)

            idx_pos = rng.choice(positive_idx, size=len(positive_idx), replace=True)
            idx_neg = rng.choice(negative_idx, size=len(negative_idx), replace=True)

            idx = np.concatenate([idx_pos, idx_neg])

            y_true_boot = y_true[idx]
            y_prob_boot = y_prob[idx]
            weights     = prevalence_weights(y_true_boot)
            if len(np.unique(y_true_boot)) < 2:
                continue
            dca_dict = dca_net_benefit(y_true_boot, y_prob_boot, 0.1)
            bootstrap_nb1.append(dca_dict['net_benefit'])
            dca_dict = dca_net_benefit(y_true_boot, y_prob_boot, 0.2)
            bootstrap_nb2.append(dca_dict['net_benefit'])
            dca_dict = dca_net_benefit(y_true_boot, y_prob_boot, 0.3)
            bootstrap_nb3.append(dca_dict['net_benefit'])
        
        bootstrap_nb1 = np.array(bootstrap_nb1)
        bootstrap_nb2 = np.array(bootstrap_nb2)
        bootstrap_nb3 = np.array(bootstrap_nb3)

        original_nb1  = dca_net_benefit(y_true, y_prob, 0.1)['net_benefit']
        original_nb2  = dca_net_benefit(y_true, y_prob, 0.2)['net_benefit']
        original_nb3  = dca_net_benefit(y_true, y_prob, 0.3)['net_benefit']

        bootstrap_nb_df.append({"Model": lab, 
                                "NB (0.1 threshold) bootstrap interval": f"{[round(np.percentile(bootstrap_nb1, (1 - alpha) / 2 * 100), 4), round(np.percentile(bootstrap_nb1, (1 + alpha) / 2 * 100), 4)]}",
                                "NB (0.1 threshold) difference": round(np.percentile(bootstrap_nb1, (1 + alpha) / 2 * 100), 4) - round(np.percentile(bootstrap_nb1, (1 - alpha) / 2 * 100), 4),
                                "NB (0.2 threshold) bootstrap interval": f"{[round(np.percentile(bootstrap_nb2, (1 - alpha) / 2 * 100), 4), round(np.percentile(bootstrap_nb2, (1 + alpha) / 2 * 100), 4)]}",
                                "NB (0.2 threshold) difference": round(np.percentile(bootstrap_nb2, (1 + alpha) / 2 * 100), 4) - round(np.percentile(bootstrap_nb2, (1 - alpha) / 2 * 100), 4),
                                "NB (0.3 threshold) bootstrap interval": f"{[round(np.percentile(bootstrap_nb3, (1 - alpha) / 2 * 100), 4), round(np.percentile(bootstrap_nb3, (1 + alpha) / 2 * 100), 4)]}",
                                "NB (0.3 threshold) difference": round(np.percentile(bootstrap_nb3, (1 + alpha) / 2 * 100), 4) - round(np.percentile(bootstrap_nb3, (1 - alpha) / 2 * 100), 4)})
    return bootstrap_nb_df

def paired_nb_bootstrap(pred_prob_lst, gt_prob_lst, labels, n_bootstrap=2000, alpha=0.95, random_state=42):
    label_1    = "MIRACLE_C"
    return_lst = list()
    for label_2 in labels:
        y_true     = gt_prob_lst[labels.index(label_1)]
        y_prob_A   = pred_prob_lst[labels.index(label_1)]
        y_prob_B   = pred_prob_lst[labels.index(label_2)]
        rng        = np.random.default_rng(random_state)
        n          = len(y_true)

        original_nb1_a   = dca_net_benefit(y_true, y_prob_A, 0.1)['net_benefit']
        original_nb2_a   = dca_net_benefit(y_true, y_prob_A, 0.2)['net_benefit']
        original_nb3_a   = dca_net_benefit(y_true, y_prob_A, 0.3)['net_benefit']

        original_nb1_b   = dca_net_benefit(y_true, y_prob_B, 0.1)['net_benefit']
        original_nb2_b   = dca_net_benefit(y_true, y_prob_B, 0.2)['net_benefit']
        original_nb3_b   = dca_net_benefit(y_true, y_prob_B, 0.3)['net_benefit']

        original_diff_nb1 = original_nb1_a - original_nb1_b
        original_diff_nb2 = original_nb2_a - original_nb2_b
        original_diff_nb3 = original_nb3_a - original_nb3_b

        y_true      = np.asarray(y_true)
        y_prob_A    = np.asarray(y_prob_A)
        y_prob_B    = np.asarray(y_prob_B)
        nb1_boot_di = list()
        nb2_boot_di = list()
        nb3_boot_di = list()
        for _ in range(n_bootstrap):
            positive_idx = np.flatnonzero(y_true == 1)
            negative_idx = np.flatnonzero(y_true == 0)

            idx_pos = rng.choice(positive_idx, size=len(positive_idx), replace=True)
            idx_neg = rng.choice(negative_idx, size=len(negative_idx), replace=True)

            idx = np.concatenate([idx_pos, idx_neg])
            
            y_true_boot   = y_true[idx]
            y_prob_A_boot = y_prob_A[idx]
            y_prob_B_boot = y_prob_B[idx]
            if len(np.unique(y_true_boot)) < 2:
                continue
            
            nb1_a_boot  = dca_net_benefit(y_true_boot, y_prob_A_boot, 0.1)['net_benefit']
            nb2_a_boot  = dca_net_benefit(y_true_boot, y_prob_A_boot, 0.2)['net_benefit']
            nb3_a_boot  = dca_net_benefit(y_true_boot, y_prob_A_boot, 0.3)['net_benefit']

            nb1_b_boot  = dca_net_benefit(y_true_boot, y_prob_B_boot, 0.1)['net_benefit']
            nb2_b_boot  = dca_net_benefit(y_true_boot, y_prob_B_boot, 0.2)['net_benefit']
            nb3_b_boot  = dca_net_benefit(y_true_boot, y_prob_B_boot, 0.3)['net_benefit']

            nb1_boot_di.append(nb1_a_boot - nb1_b_boot)
            nb2_boot_di.append(nb2_a_boot - nb2_b_boot)
            nb3_boot_di.append(nb3_a_boot - nb3_b_boot)
        
        nb1_boot_di = np.array(nb1_boot_di)
        nb2_boot_di = np.array(nb2_boot_di)
        nb3_boot_di = np.array(nb3_boot_di)

        return_lst.append({"Model": label_2,
                        "NB 0.1 threshold bootstrap_interval": f"{round(original_diff_nb1, 4)}{[round(np.percentile(nb1_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(nb1_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "NB 0.2 threshold bootstrap_interval": f"{round(original_diff_nb2, 4)}{[round(np.percentile(nb2_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(nb2_boot_di, (1 + alpha) / 2 * 100), 4)]}",
                        "NB 0.3 threshold bootstrap_interval": f"{round(original_diff_nb3, 4)}{[round(np.percentile(nb3_boot_di, (1 - alpha) / 2 * 100), 4), round(np.percentile(nb3_boot_di, (1 + alpha) / 2 * 100), 4)]}"})
    return return_lst

if __name__ == "__main__":
    path_to_probs                      = "model_manifest_example.json"
    path_to_save                       = "outputs"
    pred_prob_lst, gt_prob_lst, labels = load_prob_gt_label(path_to_probs)

    # Deterministic metrics bootstrap and paired bootstrap 95% CI calculations
    bootstrap_auc_dict          = bootstrap_auc_ci(gt_prob_lst, pred_prob_lst, labels)
    df                          = pd.DataFrame(bootstrap_auc_dict)
    df.to_excel(f"{path_to_save}/bootstrap_auc.xlsx", index = False)
    bootstrap_tpr_at_fpr_dict_2 = bootstrap_tpr_at_fpr_ci(gt_prob_lst, pred_prob_lst, labels, 0.2)
    df                          = pd.DataFrame(bootstrap_tpr_at_fpr_dict_2)
    df.to_excel(f"{path_to_save}/bootstrap_tpr2.xlsx", index = False)
    bootstrap_tpr_at_fpr_dict_3 = bootstrap_tpr_at_fpr_ci(gt_prob_lst, pred_prob_lst, labels, 0.3)
    df                          = pd.DataFrame(bootstrap_tpr_at_fpr_dict_3)
    df.to_excel(f"{path_to_save}/bootstrap_tpr3.xlsx", index = False)

    paired_auc = paired_bootstrap_auc(gt_prob_lst, pred_prob_lst, labels)
    df         = pd.DataFrame(paired_auc)
    df.to_excel(f"{path_to_save}/paired_auc.xlsx", index = False)
    paired_auc = paired_bootstrap_tpr(gt_prob_lst, pred_prob_lst, labels, 0.2)
    df         = pd.DataFrame(paired_auc)
    df.to_excel(f"{path_to_save}/paired_tpr2.xlsx", index = False)
    paired_auc = paired_bootstrap_tpr(gt_prob_lst, pred_prob_lst, labels, 0.3)
    df         = pd.DataFrame(paired_auc)
    df.to_excel(f"{path_to_save}/paired_tpr3.xlsx", index = False)


    # Calibration metrics bootstrap and paired bootstrap 95% CI calculations
    cali_dict = bootstrap_calibration_metrics(gt_prob_lst, pred_prob_lst, labels)
    cali_df   = pd.DataFrame(cali_dict)
    cali_df.to_excel(f"{path_to_save}/bootstrap_cal.xlsx", index = False)

    paired_cali    = paired_bootstrap_calibration(gt_prob_lst, pred_prob_lst, labels)
    paired_cali_df = pd.DataFrame(paired_cali)
    paired_cali_df.to_excel(f"{path_to_save}/paired_bootstrap_cal.xlsx", index = False)

    # DCA metrics bootstrap and paired bootstrap 95% CI calculations
    nb_dict = nb_bootstrap(pred_prob_lst, gt_prob_lst, labels)
    nb_df   = pd.DataFrame(nb_dict)
    nb_df.to_excel(f"{path_to_save}/bootstrap_nb.xlsx", index = False)

    nb_dict = paired_nb_bootstrap(pred_prob_lst, gt_prob_lst, labels)
    nb_df   = pd.DataFrame(nb_dict)
    nb_df.to_excel(f"{path_to_save}/paired_bootstrap_nb.xlsx", index = False)