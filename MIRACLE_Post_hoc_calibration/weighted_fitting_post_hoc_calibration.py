import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

def prevalence_weights(y_true, target_prevalence, normalize=True):
    y     = np.asarray(y_true).reshape(-1).astype(float)
    q     = y.mean()
    w_pos = target_prevalence / q
    w_neg = (1.0 - target_prevalence) / (1.0 - q)
    w     = np.where(y == 1, w_pos, w_neg).astype(float)
    return w

def clip_probabilities(p, eps=1e-12):
    return np.clip(np.asarray(p, dtype=np.float64).reshape(-1), eps, 1.0 - eps)

def probability_to_logit(p, eps=1e-12):
    p = clip_probabilities(p, eps)
    return np.log(p / (1.0 - p))

def weighted_nll(y_true, y_prob, weights):
    y = np.asarray(y_true).reshape(-1).astype(float)
    p = clip_probabilities(y_prob)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    losses = -(y * np.log(p) + (1.0-y) * np.log(1.0-p))
    return float(np.average(losses, weights=w))

def weighted_brier(y_true, y_prob, weights):
    y = np.asarray(y_true).reshape(-1).astype(float)
    p = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    return float(np.average((p-y)**2, weights=w))

def weighted_ece_equal_freq(y_true, y_prob, target_prevalence=812/3094, n_bins=5):
    y = np.asarray(y_true).reshape(-1).astype(float)
    p = np.asarray(y_prob).reshape(-1).astype(float)
    weights = prevalence_weights(y, target_prevalence)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    total_weight = weights.sum()
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        wb = weights[idx]
        bin_weight = wb.sum()
        mean_probability = np.average(p[idx], weights=wb)
        observed_rate = np.average(y[idx], weights=wb)
        ece += (bin_weight / total_weight) * abs(observed_rate - mean_probability)
    return float(ece)

class WeightedBetaCalibration:
    def __init__(self, mode="abm", eps=1e-12):
        self.mode = mode
        self.eps = eps
        self.a_ = None
        self.b_ = None
        self.c_ = None
        self.optimization_result_ = None
    def _features(self, p):
        p = clip_probabilities(p, self.eps)
        log_p = np.log(p)
        log_one_minus_p = np.log1p(-p)
        return (log_p, log_one_minus_p)
    def fit(self, probabilities, labels, sample_weight):
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        p = clip_probabilities(probabilities, self.eps)
        log_p, log_one_minus_p = self._features(p)
        if self.mode == "abm":
            def objective(theta):
                a, b, c = theta
                z       = a * log_p - b * log_one_minus_p + c
                q       = expit(z)
                return weighted_nll(y, q, w)
            initial = np.array([1.0, 1.0, 0.0], dtype=np.float64)
            bounds  = [(0.0, None), (0.0, None), (None, None)]
            result  = minimize(objective, x0=initial, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-10})
            self.a_ = float(result.x[0])
            self.b_ = float(result.x[1])
            self.c_ = float(result.x[2])
        else:
            logit_p = log_p - log_one_minus_p
            def objective(theta):
                a = theta[0]
                q = expit(a * logit_p)
                return weighted_nll(y, q, w)
            result = minimize(objective, x0=np.array([1.0]),
                                method="L-BFGS-B", bounds=[(0.0, None)],
                                options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-10})
            self.a_ = float(result.x[0])
            self.b_ = self.a_
            self.c_ = 0.0
        self.optimization_result_ = result
        return self
    def predict(self, probabilities):
        p               = clip_probabilities(probabilities, self.eps)
        log_p           = np.log(p)
        log_one_minus_p = np.log1p(-p)
        z               = self.a_ * log_p - self.b_ * log_one_minus_p + self.c_
        return expit(z)

def weighted_beta_3fold_cv(val_probabilities, val_labels, mode="abm", target_prevalence=812/3094, random_state=42):
    p = np.asarray(val_probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(val_labels, dtype=int).reshape(-1)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    oof = np.zeros_like(p, dtype=np.float64)
    fold_rows = []
    for fold, (fit_idx, holdout_idx) in enumerate(skf.split(p, y), start=1):
        fit_weights = prevalence_weights(y[fit_idx], target_prevalence)
        calibrator  = WeightedBetaCalibration(mode=mode)
        calibrator.fit(p[fit_idx], y[fit_idx], fit_weights)
        holdout_calibrated = calibrator.predict(p[holdout_idx])
        oof[holdout_idx] = holdout_calibrated
        holdout_weights = prevalence_weights(y[holdout_idx], target_prevalence)
        fold_rows.append({"fold": fold,
                            "a": calibrator.a_,
                            "b": calibrator.b_,
                            "c": calibrator.c_,
                            "weighted_Brier": weighted_brier(y[holdout_idx], holdout_calibrated, holdout_weights),
                            "weighted_NLL": weighted_nll(y[holdout_idx], holdout_calibrated, holdout_weights)})
    full_val_weights = prevalence_weights(y, target_prevalence)
    oof_metrics = {"weighted_ECE": weighted_ece_equal_freq(y,
                                                        oof,
                                                        target_prevalence,
                                                        n_bins=5),
                    "weighted_Brier": weighted_brier(y,
                                                    oof,
                                                    full_val_weights),
                    "weighted_NLL": weighted_nll(y,
                                                oof,
                                                full_val_weights)}
    final_weights    = prevalence_weights(y, target_prevalence)
    final_calibrator = WeightedBetaCalibration(mode=mode)
    final_calibrator.fit(p, y, final_weights)
    return {"mode": mode,
            "oof_probabilities": oof,
            "oof_metrics": oof_metrics,
            "fold_metrics": pd.DataFrame(fold_rows),
            "final_calibrator": final_calibrator,
            "final_parameters": {
                "a": final_calibrator.a_,
                "b": final_calibrator.b_,
                "c": final_calibrator.c_}}

class WeightedPlattScaler:
    def __init__(self, eps=1e-12):
        self.eps = eps
        self.slope_ = None
        self.intercept_ = None
        self.optimization_result_ = None
    def fit(self, probabilities, labels, sample_weight):
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        logits = probability_to_logit(probabilities, self.eps)
        def objective(theta):
            slope, intercept = theta
            calibrated = expit(slope * logits + intercept)
            return weighted_nll(y, calibrated, w)
        result = minimize(objective,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="BFGS",
            options={"maxiter": 5000, "gtol": 1e-10})
        self.slope_ = float(result.x[0])
        self.intercept_ = float(result.x[1])
        self.optimization_result_ = result
        return self
    def predict(self, probabilities):
        logits = probability_to_logit(probabilities, self.eps)
        return expit(self.slope_ * logits + self.intercept_)

class WeightedTemperatureScaler:
    def __init__(self, eps=1e-12):
        self.eps = eps
        self.temperature_ = None
        self.optimization_result_ = None
    def fit(self, probabilities, labels, sample_weight, initial_temperature=1.0):
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        logits = probability_to_logit(probabilities, self.eps)
        def objective(log_temperature):
            log_T      = float(np.asarray(log_temperature).reshape(-1)[0])
            T          = np.exp(log_T)
            calibrated = expit(logits / T)
            return weighted_nll(y, calibrated, w)
        result = minimize(objective,
                        x0=np.array([np.log(initial_temperature)], dtype=np.float64),
                        method="BFGS",
                        options={"maxiter": 5000, "gtol": 1e-10})
        self.temperature_         = float(np.exp(result.x[0]))
        self.optimization_result_ = (result)
        return self
    def predict(self, probabilities):
        logits = probability_to_logit(probabilities, self.eps)
        return expit(logits / self.temperature_)

def calibrate_one_model(val_probabilities, val_labels, test_probabilities, target_prevalence=812/3094, beta_modes=("a", "abm")):
    val_p = np.asarray(val_probabilities, dtype=np.float64).reshape(-1)
    val_y = np.asarray(val_labels, dtype=int).reshape(-1)
    test_p = np.asarray(test_probabilities, dtype=np.float64).reshape(-1)
    beta_results = dict()
    for mode in beta_modes:
        cv_result = weighted_beta_3fold_cv(val_p, val_y, mode=mode, target_prevalence=target_prevalence)
        test_calibrated = cv_result["final_calibrator"].predict(test_p)
        beta_results[mode] = {"test_probabilities": test_calibrated,
                            "oof_validation_metrics": cv_result["oof_metrics"],
                            "final_parameters": cv_result["final_parameters"],
                            "fold_metrics": cv_result["fold_metrics"]}
    best_beta_mode = min(beta_modes, key=lambda mode: beta_results[mode]["oof_validation_metrics"]["weighted_NLL"])

    val_weights = prevalence_weights(val_y, target_prevalence)
    platt       = WeightedPlattScaler()
    platt.fit(val_p, val_y, val_weights)
    platt_test = platt.predict(test_p)

    temperature = WeightedTemperatureScaler()
    temperature.fit(val_p, val_y, val_weights)
    temperature_test = temperature.predict(test_p)

    return {"raw": test_p,
            "beta_a":beta_results["a"]["test_probabilities"] if "a" in beta_results else None,
            "beta_abm": beta_results["abm"]["test_probabilities"] if "abm" in beta_results else None,
            "best_beta_mode": best_beta_mode,
            "best_beta": beta_results[best_beta_mode]["test_probabilities"],
            "platt": platt_test,
            "temperature": temperature_test,
            "parameters": {"beta": beta_results,
                            "platt": {"slope": platt.slope_, "intercept": platt.intercept_},
                            "temperature": {"T": temperature.temperature_}}}

def calibrate_miracle_variants(val_probabilities_by_model, test_probabilities_by_model, val_labels, test_labels=None, target_prevalence=812/3094, beta_modes=("a", "abm")):
    results = dict()
    for name in val_probabilities_by_model:
        if name not in test_probabilities_by_model:
            raise KeyError(f"No test probabilities provided for {name}")
        print("\n" + "=" * 70)
        print(f"Calibrating: {name}")
        result = calibrate_one_model(val_probabilities=val_probabilities_by_model[name],
                                    val_labels=val_labels,
                                    test_probabilities=test_probabilities_by_model[name],
                                    target_prevalence=target_prevalence,
                                    beta_modes=beta_modes)
        results[name] = result
        print("Best Beta mode by weighted OOF NLL:", result["best_beta_mode"])
        print("Platt slope/intercept:", result["parameters"]["platt"])
        print("Temperature:", result["parameters"]["temperature"])
    return results

if __name__ == "__main__":
    with open("Path to probabilities on test set for all MIRACLE variants", "r") as js:
        old_test_probs = json.load(js)
    test_probs = dict()
    with open(old_test_probs['MIRACLE_DS'], "r") as js:
        file_json = json.load(js)
    test_probs['MIRACLE_DS'] = file_json['y_pred_proba']
    with open(old_test_probs['MIRACLE_Llama'], "r") as js:
        file_json = json.load(js)
    test_probs['MIRACLE_Llama'] = file_json['y_pred_proba']
    with open(old_test_probs['MIRACLE_openbio'], "r") as js:
        file_json = json.load(js)
    test_probs['MIRACLE_openbio'] = file_json['y_pred_proba']
    test_labels                   = file_json['y_test']

    val_probabilities = dict()
    with open("Path to val probabilities for MIRACLE-DS variant", "r") as js:
        file_json = json.load(js)
    val_probabilities['MIRACLE_DS'] = file_json['y_pred_proba']
    with open("Path to val probabilities for MIRACLE-Llama variant", "r") as js:
        file_json = json.load(js)
    val_probabilities['MIRACLE_Llama'] = file_json['y_pred_proba']
    with open("Path to val probabilities for MIRACLE-OpenBioLLM variant", "r") as js:
        file_json = json.load(js)
    val_probabilities['MIRACLE_openbio'] = file_json['y_pred_proba']
    validation_labels                    = file_json['y_test']
    
    calibration_results = calibrate_miracle_variants(val_probabilities_by_model=val_probabilities,
                                                    test_probabilities_by_model=test_probs,
                                                    val_labels=validation_labels,
                                                    test_labels=test_labels,
                                                    target_prevalence=812/3094,
                                                    beta_modes=("a", "abm"))
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_DS"]["best_beta"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Beta calibrated test probabilities for MIRACLE-DS variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_Llama"]["best_beta"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Beta calibrated test probabilities for MIRACLE-Llama variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_openbio"]["best_beta"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Beta calibrated test probabilities for MIRACLE-OpenBioLLM variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_DS"]["platt"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Platt calibrated test probabilities for MIRACLE-DS variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_Llama"]["platt"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Platt calibrated test probabilities for MIRACLE-Llama variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_openbio"]["platt"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Platt calibrated test probabilities for MIRACLE-OpenBioLLM variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_DS"]["temperature"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Temperature scaling over logits calibrated test probabilities for MIRACLE-DS variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_Llama"]["temperature"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Temperature scaling over logits calibrated test probabilities for MIRACLE-Llama variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)
    
    prob_dict                 = dict()
    prob_dict['y_pred_proba'] = calibration_results["MIRACLE_openbio"]["temperature"].tolist()
    prob_dict['y_test']       = test_labels
    with open("Path to Temperature scaling over logits calibrated test probabilities for MIRACLE-OpenBioLLM variant", "w") as js:
        json.dump(prob_dict, js, indent = 4)