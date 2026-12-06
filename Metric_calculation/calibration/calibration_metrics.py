import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import plotly.graph_objects as go
import plotly.express as px

def prevalence_weights(y_true, target_prevalence, normalize=True):  # prevelance weights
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

def weighted_bin_ids(probabilities, weights, n_bins=5, strategy="weighted_quantile"):  # create bin assignments
    p = np.asarray(probabilities).reshape(-1)
    w = np.asarray(weights).reshape(-1)
    if strategy == "uniform":
        edges   = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.digitize(p, edges[1:-1], right=False)
        return bin_ids
    elif strategy == "weighted_quantile":
        order             = np.argsort(p)
        sorted_weights    = w[order]
        cumulative_weight = np.cumsum(sorted_weights)
        weighted_position = (cumulative_weight - 0.5 * sorted_weights) / cumulative_weight[-1]
        sorted_bin_ids    = np.floor(weighted_position * n_bins).astype(int)
        sorted_bin_ids    = np.clip(sorted_bin_ids, 0, n_bins - 1)
        bin_ids           = np.empty_like(sorted_bin_ids)
        bin_ids[order]    = sorted_bin_ids
        return bin_ids

def weighted_reliability_table(y_true, y_prob, target_prevalence, n_bins=5):  # weighted reliability table + ECE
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

def weighted_calibration_regression(y_true, y_prob, weights, eps=1e-7):  # CITL and joint calibration intercept and slope
    y                 = np.asarray(y_true).reshape(-1).astype(float)
    p                 = np.clip(np.asarray(y_prob).reshape(-1).astype(float), eps, 1.0 - eps)
    w                 = np.asarray(weights).reshape(-1).astype(float)
    lp                = np.log(p / (1.0 - p))
    X_intercept       = np.ones((len(y), 1))
    citl_model        = sm.GLM(y, X_intercept, family=sm.families.Binomial(), offset=lp, freq_weights=w)
    citl_fit          = citl_model.fit()
    citl              = float(citl_fit.params[0])
    X                 = sm.add_constant(lp)
    calibration_model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w)
    calibration_fit   = calibration_model.fit()
    joint_intercept   = float(calibration_fit.params[0])
    slope             = float(calibration_fit.params[1])
    return {"CITL": citl, "calibration_intercept": joint_intercept, "calibration_slope": slope}

def evaluate_population_calibration(y_true, y_prob, target_prevalence, n_bins=5, bin_strategy="weighted_quantile"):  # evaluate single model probabilities
    y                            = np.asarray(y_true).reshape(-1)
    p                            = np.asarray(y_prob).reshape(-1)
    weights                      = prevalence_weights(y, target_prevalence=target_prevalence)
    reliability, ece             = weighted_reliability_table(y, p, target_prevalence)
    calibration                  = weighted_calibration_regression(y, p, weights)
    weighted_observed_prevalence = np.average(y, weights=weights)
    weighted_mean_prediction     = np.average(p, weights=weights)
    results                      = {"sample_prevalence":            y.mean(),
                                    "target_prevalence":            target_prevalence,
                                    "weighted_observed_prevalence": weighted_observed_prevalence,
                                    "weighted_mean_prediction":     weighted_mean_prediction,
                                    "weighted_ECE":                 ece,
                                    "weighted_Brier":               weighted_brier(y, p, weights),
                                    "weighted_NLL":                 weighted_nll(y, p, weights),
                                    "CITL":                         calibration["CITL"],
                                    "calibration_intercept":        calibration["calibration_intercept"],
                                    "calibration_slope":            calibration["calibration_slope"]}
    return results, reliability

def compare_models_calibration(y_true, probabilities_by_model, target_prevalence, n_bins=5, bin_strategy="weighted_quantile"):
    summary_rows, reliability_tables = list(), dict()
    for model_name, probs in probabilities_by_model.items():
        # if model_name in ['GBC', 'LR', 'MIRACLE_DS', 'MIRACLE_Llama', 'MIRACLE_openbio', 'MIRACLE_DS_beta', 'MIRACLE_C']: # for keeping just main model
            metrics, reliability           = evaluate_population_calibration(y_true, probs, target_prevalence=target_prevalence, n_bins=n_bins, bin_strategy=bin_strategy)
            metrics["Model"]               = model_name
            reliability_tables[model_name] = reliability
            summary_rows.append(metrics)
    summary_df = pd.DataFrame(summary_rows)
    columns    = ["Model", "sample_prevalence", "target_prevalence","weighted_observed_prevalence", "weighted_mean_prediction", "weighted_ECE", "weighted_Brier", "weighted_NLL", "CITL", "calibration_intercept", "calibration_slope"]
    summary_df = summary_df[columns]
    return summary_df, reliability_tables

def plot_weighted_reliability(reliability_tables, target_prevalence, title=None):
    if title is None:
        title = (f"Population-adjusted reliability diagram (target PPC prevalence = {target_prevalence:.1%})")
    colors = px.colors.qualitative.Dark24
    symbols = ["circle", "square", "diamond",
                "triangle-up", "triangle-down",
                "cross", "x", "star",
                "pentagon", "hexagon",
                "triangle-left", "triangle-right",
                "hourglass", "bowtie", "asterisk"]
    fig    = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                            mode="lines",
                            name="Perfect calibration",
                            line=dict(color="black", dash="dash", width=2),
                            hoverinfo="skip"))
    for i, (model_name, table) in enumerate(reliability_tables.items()):
        color      = colors[i % len(colors)]
        symbol     = symbols[i % len(symbols)]
        hover_text = list()
        for _, row in table.iterrows():
            hover_text.append(f"<b>{model_name}</b><br>"
                            f"Bin: {int(row['bin'])}<br>"
                            f"Weighted predicted risk: "
                            f"{row['mean_predicted_probability']:.3f}<br>"
                            f"Weighted observed rate: "
                            f"{row['observed_event_rate']:.3f}<br>"
                            f"Absolute gap: "
                            f"{row['absolute_gap']:.3f}<br>"
                            f"Target-population mass: "
                            f"{row['population_mass']:.1%}<br>"
                            f"Raw patients: "
                            f"{int(row['raw_n'])}")
        fig.add_trace(go.Scatter(x=table["mean_predicted_probability"],
                                y=table["observed_event_rate"],
                                mode="lines+markers",
                                name=model_name,
                                marker=dict(
                                size=9,
                                color=color,
                                symbol=symbol,
                                line=dict(color="white", width=0.7)),
                                line=dict(color=color, width=2),
                                text=hover_text,
                                hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(xaxis_title=("Weighted mean predicted PPC probability"),
                    yaxis_title=("Weighted observed PPC rate"),
                    template="plotly_white",
                    width=1000,
                    height=1000,
                    legend=dict(title="Model", x=0.35, y=1, xanchor="right", yanchor="top"),
                    hovermode="closest")
    fig.update_xaxes(range=[0, 1], dtick=0.1, constrain="domain")
    fig.update_yaxes(range=[0, 1], dtick=0.1, scaleanchor="x", scaleratio=1)
    return fig

def making_prob_dict(old_prob_path, temp_prob_path, platt_prob_path, beta_prob_path, miracle_c_ds):
    prob_dict, gt_lst = dict(), list()
    with open(old_prob_path, "r") as js:
        old_probs_gt = json.load(js)
    for label in old_probs_gt:
        with open(old_probs_gt[label], "r") as js:
            label_probs = json.load(js)
        prob_dict[label] = label_probs['y_pred_proba']
    
    with open(beta_prob_path, "r") as js:
        beta_probs_gt = json.load(js)
    for label in beta_probs_gt:
        if "MIRACLE" in label:
            with open(beta_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_beta"] = label_probs['y_pred_proba']
    
    with open(platt_prob_path, "r") as js:
        platt_probs_gt = json.load(js)
    for label in platt_probs_gt:
        if "MIRACLE" in label:
            with open(platt_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_platt"] = label_probs['y_pred_proba']
    
    with open(temp_prob_path, "r") as js:
        temp_probs_gt = json.load(js)
    for label in temp_probs_gt:
        if "MIRACLE" in label:
            with open(temp_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_temp"] = label_probs['y_pred_proba']
    
    with open(miracle_c_ds, "r") as js:
        label_probs = json.load(js)
    label            = f'MIRACLE_C'
    prob_dict[label] = label_probs['y_pred_proba']
    gt_lst           = label_probs['y_test']
    return gt_lst, prob_dict

if __name__ == "__main__":
    prevalence                  = 812/3094 # prevalence for calculation
    old_prob_path               = "Prediction JSON for baseline and MIRACLE variants"
    temp_prob_path              = "Prediction JSON for temperature scaling over logits post hoc method for MIRACLE variants"
    platt_prob_path             = "Prediction JSON for Platt scaling post hoc method for MIRACLE variants"
    beta_prob_path              = "Prediction JSON for Beta calibration post hoc method for MIRACLE variants"
    miracle_c_ds                = "Prediction JSON for MIRACLE-C"
    gt_lst, prob_dict           = making_prob_dict(old_prob_path, temp_prob_path, platt_prob_path, beta_prob_path, miracle_c_ds)
    summary, reliability_tables = compare_models_calibration(gt_lst, prob_dict, target_prevalence=prevalence, n_bins=5, bin_strategy="weighted_quantile")
    summary.to_excel("Path to save calibration metrics excel file", index = False)
    print(summary.round(4).to_string(index=False))

    fig = plot_weighted_reliability(reliability_tables, target_prevalence=prevalence)
    fig.write_image("Path to save reliability plot")