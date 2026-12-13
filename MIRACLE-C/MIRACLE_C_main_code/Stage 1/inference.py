import os, json, argparse, random
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, log_loss
import plotly.express as px
from model import building_model
from dataloader import Global_label

def set_seed(seed = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def prevalence_weights(y_true, target_prevalence=812/3094):
    y_true            = np.asarray(y_true).reshape(-1).astype(float)
    sample_prevalence = y_true.mean()
    w_pos             = target_prevalence / sample_prevalence
    w_neg             = (1.0 - target_prevalence) / (1.0 - sample_prevalence)
    weights           = np.where(y_true == 1, w_pos, w_neg)
    return weights

def weighted_brier(y_true, y_prob, target_prevalence=812/3094):
    y_true  = np.asarray(y_true).reshape(-1)
    y_prob  = np.asarray(y_prob).reshape(-1)
    weights = prevalence_weights(y_true, target_prevalence)
    return np.average((y_prob - y_true) ** 2, weights=weights)

def weighted_log_loss(y_true, y_prob, target_prevalence=812/3094, eps=1e-7):
    y_true         = np.asarray(y_true).reshape(-1)
    y_prob         = np.asarray(y_prob).reshape(-1)
    y_prob         = np.clip(y_prob, eps, 1.0 - eps)
    weights        = prevalence_weights(y_true, target_prevalence)
    per_sample_nll = -(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    return np.average(per_sample_nll, weights=weights)

def weighted_ece_equal_freq(y_true, y_prob, target_prevalence=812/3094, n_bins=5):
    y_true       = np.asarray(y_true).reshape(-1)
    y_prob       = np.asarray(y_prob).reshape(-1)
    weights      = prevalence_weights(y_true, target_prevalence)
    order        = np.argsort(y_prob)
    bins         = np.array_split(order, n_bins)
    total_weight = weights.sum()
    ece          = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        bin_weights      = weights[idx]
        bin_weight       = bin_weights.sum()
        mean_probability = np.average(y_prob[idx], weights=bin_weights)
        observed_rate    = np.average(y_true[idx], weights=bin_weights)
        ece += (bin_weight / total_weight) * abs(observed_rate - mean_probability)
    return ece

def tpr_at_fpr(fpr, tpr, target_fpr):
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))

def custom_collate_fn(batch):
    clinical_batch  = torch.stack([item[0] for item in batch], dim=0)
    radiology_batch = torch.stack([item[1] for item in batch], dim=0)
    target_batch    = torch.stack([item[3] for item in batch], dim=0)
    remarks_batch   = torch.stack([item[2] for item in batch], dim=0)
    index_batch     = torch.tensor([item[4] for item in batch], dtype=torch.long)
    record_batch    = torch.tensor([item[5] for item in batch], dtype=torch.long)
    return clinical_batch, radiology_batch, remarks_batch, target_batch, index_batch, record_batch

def test(model, test_loader, device):
    model.eval()
    all_targets, all_probs, record_lst = list(), list(), list()
    with torch.no_grad():
        for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, record_id_batch) in enumerate(pbar := tqdm(test_loader)):
            clinical_data, radiology_data, target_data, remark = clinical_data.to(device, non_blocking=True), radiology_data.to(device, non_blocking=True), target_data.to(device, non_blocking=True), remark.to(device, non_blocking=True)
            pred_logit                                         = model((clinical_data, radiology_data, remark))
            probs                                              = torch.sigmoid(pred_logit)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(target_data.cpu().numpy())
            record_lst.append(record_id_batch[0])
    all_probs                = np.concatenate(all_probs, axis=0).reshape(-1)
    all_targets              = np.concatenate(all_targets, axis=0).reshape(-1)
    fpr, tpr, roc_thresholds = roc_curve(all_targets, all_probs)
    youden_index             = tpr - fpr
    max_index                = np.argmax(youden_index)
    optimal_threshold        = roc_thresholds[max_index]
    auc_value                = roc_auc_score(all_targets, all_probs)
    tar_at_far_103           = tpr_at_fpr(fpr, tpr, 0.3)
    tar_at_far_102           = tpr_at_fpr(fpr, tpr, 0.2)

    wbrier = weighted_brier(all_targets, all_probs, target_prevalence=812/3094)
    wnll   = weighted_log_loss(all_targets, all_probs, target_prevalence=812/3094)
    wece   = weighted_ece_equal_freq(all_targets, all_probs, target_prevalence=812/3094, n_bins=5)

    return tar_at_far_102, tar_at_far_103, auc_value, wbrier, wnll, wece

def single_ckpt_run(args, path_to_ckpt):
    device              = torch.device("cuda")
    ckpt                = torch.load(f"{path_to_ckpt}", map_location=device)
    test_dataset        = Global_label(split = "test", remarks_file = args.remarks, human = False)
    test_loader         = DataLoader(test_dataset, batch_size = args.test_batch_size, shuffle = False, num_workers = 8, pin_memory = True, collate_fn = custom_collate_fn)
    model               = building_model()
    model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run = test(model, test_loader, device)

    print(f"AUC        : {auc_value}")
    print(f"TAR@FAR=0.2: {tar_at_far_102}")
    print(f"TAR@FAR=0.3: {tar_at_far_103}")
    print(f"ECE        : {ece_run}")
    print(f"Brier Score: {brier_score_run}")
    print(f"LogLoss    : {log_loss_run}")
    return auc_value, tar_at_far_102, tar_at_far_103, ece_run, brier_score_run, log_loss_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-r', '--remarks', type=str, default='dsr1_32b', help='remarks file')
    parser.add_argument('-tbs', '--test_batch_size', type=int, default=200, help='batch size for testing')
    args = parser.parse_args()

    path_to_ckpt = "Path to downloaded checkpoint"
    single_ckpt_run(args, path_to_ckpt)