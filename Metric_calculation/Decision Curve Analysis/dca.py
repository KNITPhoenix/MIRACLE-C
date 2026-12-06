import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

def dca_net_benefit(y_true, y_prob, threshold, target_prevalence):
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

def treat_all_net_benefit(threshold, target_prevalence):
    threshold_odds = threshold / (1.0 - threshold)
    return target_prevalence - (1.0 - target_prevalence) * threshold_odds

def standardized_net_benefit(net_benefit, target_prevalence):
    return net_benefit / target_prevalence

def interventions_avoided_per_100(model_nb, treat_all_nb, threshold):
    return (model_nb - treat_all_nb) * (1.0 - threshold) / threshold * 100.0

def dca_threshold_table(y_true, probabilities_by_model, target_prevalence, thresholds=(0.10, 0.20, 0.30)):
    rows = list()
    for threshold in thresholds:
        nb_all  = treat_all_net_benefit(threshold, target_prevalence)
        snb_all = standardized_net_benefit(nb_all, target_prevalence)
        for model_name, probs in probabilities_by_model.items():
            result  = dca_net_benefit(y_true, probs, threshold, target_prevalence=target_prevalence)
            avoided = interventions_avoided_per_100(result["net_benefit"], nb_all, threshold)
            rows.append({"Model":                                         model_name,
                        "Threshold":                                      threshold,
                        "Net Benefit":                                    result["net_benefit"],
                        "NB gain vs Treat-All":                           result["net_benefit"] - nb_all,
                        "Net interventions avoided per 100 vs Treat-All": avoided})
    return pd.DataFrame(rows), rows

def calculate_dca_curves(y_true, probabilities_by_model, target_prevalence, threshold_min=0.0, threshold_max=0.40, threshold_step=0.005):
    thresholds = np.arange(threshold_min, threshold_max + threshold_step / 2, threshold_step)
    rows       = list()
    for threshold in thresholds:
        nb_all = treat_all_net_benefit(threshold, target_prevalence)
        rows.append({"Model":                   "Treat All",
                    "Threshold":                threshold,
                    "Net Benefit":              nb_all,
                    "Standardized Net Benefit": nb_all / target_prevalence})
        rows.append({"Model":                   "Treat None",
                    "Threshold":                threshold,
                    "Net Benefit":              0.0,
                    "Standardized Net Benefit": 0.0})
        for model_name, probs in (probabilities_by_model.items()):
            if model_name in ['LR', 'GBC', 'MIRACLE_originial_DS', 'MIRACLE_beta_DS', 'MIRACLE_C']:
                result = dca_net_benefit(y_true=y_true, y_prob=probs, threshold=threshold, target_prevalence=target_prevalence)
                rows.append({"Model":                   model_name,
                            "Threshold":                threshold,
                            "Net Benefit":              result["net_benefit"],
                            "Standardized Net Benefit": result["standardized_net_benefit"]})
    return pd.DataFrame(rows)

def plot_dca(dca_df, target_prevalence, standardized=False, highlight_thresholds=(0.10, 0.20, 0.30)):
    colors  = px.colors.qualitative.Dark24
    symbols = ["circle", "square", "diamond",
                "triangle-up", "triangle-down",
                "cross", "x", "star",
                "pentagon", "hexagon",
                "triangle-left", "triangle-right"]
    y_col   = ("Standardized Net Benefit" if standardized else "Net Benefit")
    y_title = ("Standardized net benefit" if standardized else "Net benefit")
    title   = (f"Decision Curve Analysis (target PPC prevalence = {target_prevalence:.1%})")
    if standardized:
        title += " — standardized net benefit"
    fig = go.Figure()
    for i, model_name in enumerate(dca_df["Model"].unique()):
        color      = colors[i % len(colors)]
        symbol     = symbols[i % len(symbols)]
        model_df   = (dca_df[dca_df["Model"] == model_name].sort_values("Threshold"))
        if model_name == "Treat All":
            fig.add_trace(go.Scatter(x=model_df["Threshold"],
                                    y=model_df[y_col],
                                    mode="lines",
                                    name="Treat All",
                                    line=dict(dash="dash", width=2)))
        elif model_name == "Treat None":
            fig.add_trace(go.Scatter(x=model_df["Threshold"],
                                    y=model_df[y_col],
                                    mode="lines",
                                    name="Treat None",
                                    line=dict(dash="dot", width=2)))
        else:
            fig.add_trace(go.Scatter(x=model_df["Threshold"],
                                    y=model_df[y_col],
                                    mode="lines",
                                    name=model_name,
                                    line=dict(color=color, width=2),
                                    hovertemplate=("<b>"
                                                    + model_name
                                                    + "</b><br>"
                                                    "Threshold: %{x:.3f}<br>"
                                                    + y_title
                                                    + ": %{y:.4f}"
                                                    "<extra></extra>")))
    for threshold in highlight_thresholds:
        fig.add_vline(x=threshold,
                        line_dash="dot",
                        opacity=0.35,
                        annotation_text=(f"{threshold:.0%}"), annotation_position="top")
    fig.update_layout(title=title,
                    xaxis_title="Clinical threshold probability",
                    yaxis_title=y_title,
                    template="plotly_white",
                    width=950,
                    height=650,
                    hovermode="x unified",
                    legend=dict(title="Decision strategy"))
    fig.update_xaxes(tickformat=".0%")
    return fig

def df_to_wide(df):
    metrics          = ["Net Benefit", "NB gain vs Treat-All", "Net interventions avoided per 100 vs Treat-All"]
    thresholds       = [0.1, 0.2, 0.3]
    model_order      = df["Model"].drop_duplicates().tolist()
    df               = df.copy()
    df["Threshold"]  = pd.to_numeric(df["Threshold"])
    df_wide          = df.pivot(index="Model", columns="Threshold", values=metrics)
    expected_columns = pd.MultiIndex.from_product([metrics, thresholds])
    df_wide          = df_wide.reindex(index=model_order, columns=expected_columns)
    df_wide.columns  = [f"{'Net benefit' if metric == 'Net Benefit' else metric} ({threshold:.1f} threshold)" for metric, threshold in df_wide.columns]
    df_wide          = df_wide.reset_index()
    df_wide.to_excel("DCA_table.xlsx", index=False)

if __name__ == "__main__":
    prevalence = 812/3094
    prob_dict  = dict()
    with open("Path to manifest file for JSON files that has models' prediction on test dataset", 'r') as js:
        probs = json.load(js)
    for model in probs['models']:
        with open(probs['models'][model], "r") as js:
            model_probs = json.load(js)
        prob_dict[model] = model_probs['y_pred_proba']
    gt_lst = model_probs['y_test']

    dca_table, rows_dict = dca_threshold_table(gt_lst, prob_dict, target_prevalence=prevalence, thresholds=(0.1, 0.2, 0.3))
    df_to_wide(dca_table)
    
    dca_curve = calculate_dca_curves(gt_lst, prob_dict, prevalence)
    fig       = plot_dca(dca_curve, prevalence, standardized=False)
    fig.write_image("dca.jpg")