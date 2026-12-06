import os, json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, log_loss
import plotly.express as px
import plotly.graph_objects as go
from plotly.colors import qualitative

def tpr_at_fpr(fpr, tpr, target_fpr):
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))

def prevelance_probility_loading(path_to_probs, label):
    with open(path_to_probs, "r") as js:
        prob_json = json.load(js)
    with open(prob_json[label], "r") as js:
        prob_lst  = json.load(js)
    return prob_lst['y_test'], prob_lst['y_pred_proba']

def roc_tprs(all_targets, all_probs):
    fpr, tpr, roc_thresholds = roc_curve(all_targets, all_probs)
    auc_value                = roc_auc_score(all_targets, all_probs)
    tar_at_far_103           = tpr_at_fpr(fpr, tpr, 0.3)
    tar_at_far_102           = tpr_at_fpr(fpr, tpr, 0.2)
    return [auc_value, tar_at_far_102, tar_at_far_103]

def dictionary_creation(probs_dict_auc, probs_dict_tpr2, probs_dict_tpr3):
    return_dict = dict()
    for key in probs_dict_auc:
        return_dict[key] = {"AUC": round(probs_dict_auc[key], 4) * 100, "TPR@FPR=0.2": round(probs_dict_tpr2[key], 4) * 100, "TPR@FPR=0.3": round(probs_dict_tpr3[key], 4) * 100}
    return return_dict

def tpr_dictionary_creation(probs_dict):
    return_dict = dict()
    for model in probs_dict:
        if model != "GT":
            fpr, tpr, roc_thresholds = roc_curve(probs_dict['GT'], probs_dict[model])
            auc_value                = roc_auc_score(probs_dict['GT'], probs_dict[model])
            return_dict[model]       = {"fpr": fpr, "tpr": tpr, "auc": auc_value * 100}
    fpr_list, tpr_list, auc_list, labels = list(), list(), list(), list()
    for models in return_dict:
        fpr_list.append(return_dict[models]['fpr'])
        tpr_list.append(return_dict[models]['tpr'])
        auc_list.append(return_dict[models]['auc'])
        labels.append(models)
    return fpr_list, tpr_list, auc_list, labels

def plot_multi_roc(fpr_list, tpr_list, auc_list, labels):
    palette  = [c for c in qualitative.Set1 if c != "rgb(255,255,51)"]
    n_colors = len(palette)

    line_styles    = ["solid", "dash", "dot", "dashdot", "longdash"]
    marker_symbols = ["circle", "x", "triangle-up", "diamond", "star", "hexagon"]
    fig = go.Figure()

    for i, (fpr, tpr, auc, lbl) in enumerate(zip(fpr_list, tpr_list, auc_list, labels)):
        if lbl == "MIRACLE_C":
            color = "#D3AF37"  # Gold
        else:
            color = palette[i % n_colors]
        dash      = line_styles[i % len(line_styles)]
        symbol    = marker_symbols[i % len(marker_symbols)]
        fig.add_trace(go.Scatter(x=fpr, y=tpr,
                                    mode='lines',
                                    name=f"{lbl} (AUC={auc:.2f}%)",
                                    line=dict(color=color, dash=dash, width=4 if lbl == "MIRACLE_C" else 2)))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1],
                                mode='lines',
                                line=dict(dash='dash', color='gray'),
                                showlegend=False))

    fig.update_layout(template="plotly_white",
    xaxis=dict(
        title=dict(
            text="(1- Specificity)",
            font=dict(size=20)
        ),
        range=[0, 1],
        dtick=0.1,
        showgrid=True
    ),
    yaxis=dict(
        title=dict(
            text="Sensitivity",
            font=dict(size=20)
        ),
        range=[0, 1],
        dtick=0.1,
        showgrid=True,
        scaleanchor="x",
        scaleratio=1
    ),
    width=1000, height=1000,
    legend=dict(
        x=0.995,
        y=0.005,
        xanchor="right",
        yanchor="bottom",
        bgcolor="rgba(255,255,255,0.5)",
        font=dict(family="sans-serif", size=18),
        tracegroupgap=5
    ),
    plot_bgcolor="white",
    paper_bgcolor="white"
    )
    fig.update_xaxes(
        showline=True,
        linewidth=1, 
        linecolor="black",
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1,
        linecolor="black",
    )
    fig.update_yaxes(scaleanchor="y", scaleratio=1)
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    fig.write_image("roc.png")

def generate_all_dictionary():
    probs_dict, probs_dict_auc, probs_dict_tpr2, probs_dict_tpr3, probs_dict_brier, probs_dict_logloss, probs_dict_ece = dict(), dict(), dict(), dict(), dict(), dict(), dict()
    path_to_probs = "Path to ML baselines and original MIRACLE variant prediction JSONs"
    
    with open("Path to MIRACLE-C test split prediction JSON", "r") as js:
        miracle_c_probs = json.load(js)
    probs_dict['GT']                 = miracle_c_probs['y_test']
    probs_dict['MIRACLE_C']          = miracle_c_probs['y_pred_proba']
    probs_dict_auc['MIRACLE_C']      = roc_tprs(probs_dict['GT'], probs_dict['MIRACLE_C'])[0]
    probs_dict_tpr2['MIRACLE_C']     = roc_tprs(probs_dict['GT'], probs_dict['MIRACLE_C'])[1]
    probs_dict_tpr3['MIRACLE_C']     = roc_tprs(probs_dict['GT'], probs_dict['MIRACLE_C'])[2]

    with open(path_to_probs, "r") as js:
        gt_probs_dict = json.load(js)
    for label in gt_probs_dict:
        gt, probs = prevelance_probility_loading(path_to_probs, label)
        probs_dict[label] = probs
        probs_dict_auc[label]     = roc_tprs(gt, probs)[0]
        probs_dict_tpr2[label]    = roc_tprs(gt, probs)[1]
        probs_dict_tpr3[label]    = roc_tprs(gt, probs)[2]
    return probs_dict, probs_dict_auc, probs_dict_tpr2, probs_dict_tpr3, probs_dict_brier, probs_dict_logloss, probs_dict_ece

if __name__ == "__main__":
    probs_dict, probs_dict_auc, probs_dict_tpr2, probs_dict_tpr3, probs_dict_brier, probs_dict_logloss, probs_dict_ece = generate_all_dictionary()
    fpr_list, tpr_list, auc_list, labels = tpr_dictionary_creation(probs_dict)
    plot_multi_roc(fpr_list, tpr_list, auc_list, labels)