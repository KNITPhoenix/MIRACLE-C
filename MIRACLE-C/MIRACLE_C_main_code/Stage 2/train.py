import os, json, argparse, random, torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, log_loss
from libauc.losses import pAUC_CVaR_Loss
from libauc.optimizers import SOPA
from libauc.sampler import DualSampler
from libauc.metrics import pauc_roc_score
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

def tpr_at_fpr(fpr, tpr, target_fpr):
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))

def brier_score(gt_prob_lst, pred_prob_lst):
    return round(float(brier_score_loss(gt_prob_lst, pred_prob_lst)), 4)

def log_loss_score(gt_prob_lst, pred_prob_lst):
    return round(float(log_loss(gt_prob_lst, pred_prob_lst)), 4)

def ece_score_eq_freq(gt_prob_lst, pred_prob_lst, bins = 5):
    n_bins         = bins
    ece_score_dict = dict()
    data   = pd.DataFrame({"y_true": np.asarray(gt_prob_lst).reshape(-1), "y_pred": np.asarray(pred_prob_lst).reshape(-1)})
    data   = data.sort_values("y_pred").reset_index(drop=True)
    data["bin"] = pd.qcut(data["y_pred"], q=n_bins, duplicates="drop")
    ece = 0.0
    N   = len(data)
    bin_summary = list()
    for bin_name, group in data.groupby("bin", observed=True):
        n_bin      = len(group)
        confidence = group["y_pred"].mean()
        accuracy   = group["y_true"].mean()
        gap        = abs(accuracy - confidence)
        weight     = n_bin / N
        ece       += weight * gap
        bin_summary.append({"bin": str(bin_name),
                            "n": n_bin,
                            "mean_predicted_probability": confidence,
                            "observed_event_rate": accuracy,
                            "absolute_gap": gap,
                            "weighted_gap": weight * gap})
    return round(ece, 4)

def custom_collate_fn(batch):
    clinical_batch  = torch.stack([item[0] for item in batch], dim=0)
    radiology_batch = torch.stack([item[1] for item in batch], dim=0)
    target_batch    = torch.stack([item[3] for item in batch], dim=0)
    remarks_batch   = torch.stack([item[2] for item in batch], dim=0)
    index_batch     = torch.tensor([item[4] for item in batch], dtype=torch.long)
    record_batch    = torch.tensor([item[5] for item in batch], dtype=torch.long)
    return clinical_batch, radiology_batch, remarks_batch, target_batch, index_batch, record_batch

def train(model, train_loader, device, optimizer, pauc_loss):
    model.train()
    step_losses = list()
    for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, _) in enumerate(pbar := tqdm(train_loader)):
        clinical_data  = clinical_data.to(device, non_blocking=True)
        radiology_data = radiology_data.to(device, non_blocking=True)
        remark         = remark.to(device, non_blocking=True)
        target_data    = target_data.to(device, non_blocking=True)
        idx_batch      = idx_batch.to(device, non_blocking=True)
        optimizer.zero_grad()
        probs  = torch.sigmoid(model((clinical_data, radiology_data, remark)))
        loss   = pauc_loss(probs, target_data, idx_batch)
        loss.backward()
        optimizer.step()
        step_losses.append(loss.item())
        pbar.set_description(f"Loss {loss.item()}")
    return sum(step_losses)/len(step_losses)

def test(model, test_loader, device, epoch):
    model.eval()
    all_targets, all_probs = list(), list()
    with torch.no_grad():
        for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, _) in enumerate(pbar := tqdm(test_loader)):
            clinical_data, radiology_data, target_data, remark = clinical_data.to(device, non_blocking=True), radiology_data.to(device, non_blocking=True), target_data.to(device, non_blocking=True), remark.to(device, non_blocking=True)
            pred_logit                                         = model((clinical_data, radiology_data, remark))
            probs                                              = torch.sigmoid(pred_logit)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(target_data.cpu().numpy())
    all_probs                = np.concatenate(all_probs, axis=0).reshape(-1)
    all_targets              = np.concatenate(all_targets, axis=0).reshape(-1)
    fpr, tpr, roc_thresholds = roc_curve(all_targets, all_probs)
    youden_index             = tpr - fpr
    max_index                = np.argmax(youden_index)
    optimal_threshold        = roc_thresholds[max_index]
    auc_value                = roc_auc_score(all_targets, all_probs)
    tar_at_far_103           = tpr_at_fpr(fpr, tpr, 0.3)
    tar_at_far_102           = tpr_at_fpr(fpr, tpr, 0.2)

    # calibration numbers
    brier_score_run = brier_score(all_targets.tolist(), all_probs.tolist())
    log_loss_run    = log_loss_score(all_targets.tolist(), all_probs.tolist())
    ece_run         = ece_score_eq_freq(all_targets.tolist(), all_probs.tolist())

    # pauc
    pauc_03 = pauc_roc_score(all_targets, all_probs, max_fpr=0.3)
    pauc_02 = pauc_roc_score(all_targets, all_probs, max_fpr=0.2)

    return pauc_02, pauc_03, tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run

def main():
    parser = argparse.ArgumentParser(description='arguments for MIRACLE')
    parser.add_argument('-prev_ckpt', '--prev_ckpt', type=str, default='', help='previous ckpt')
    parser.add_argument('-r', '--remarks', type=str, default='', help='remarks file')
    parser.add_argument('-hum', '--human', action='store_true', default=False)
    parser.add_argument('-bs', '--batch_size', type=int, default=128, help='batch size for training')
    parser.add_argument('-tbs', '--test_batch_size', type=int, default=200, help='batch size for testing')
    parser.add_argument('-e', '--epochs', type=int, default=15, help='Epochs')
    parser.add_argument('-lr', '--lr', type=float, default=0.0007, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='Learning rate step gamma')
    parser.add_argument('--model_name', type=str, default=str(), help='model name')
    parser.add_argument('-beta', '--beta', type=float, default=0.3, help='beta')
    parser.add_argument('-eta', '--eta', type=float, default=0.7, help='eta')
    parser.add_argument('-sampling_rate', '--sampling_rate', type=float, default=0.5, help='sampling_rate')
    parser.add_argument('-margin', '--margin', type=float, default=0.2, help='margin')
    parser.add_argument('-weight_decay', '--weight_decay', type=float, default=0.0005, help='weight_decay')
    parser.add_argument('-seed', '--seed', type=int, default=42, help='seed')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
    args = parser.parse_args()

    checkpoint_save_path = f"Path to save checkpoints for stage 2/{args.model_name}"
    os.makedirs(f"{checkpoint_save_path}", exist_ok=True)
    use_cuda       = not args.no_cuda and torch.cuda.is_available()
    device         = torch.device("cuda" if use_cuda else "cpu")
    test_kwargs    = {'batch_size': args.test_batch_size, 'shuffle': False}
    if use_cuda:
        cuda_kwargs = {'num_workers': 8, 'pin_memory': True}
        test_kwargs.update(cuda_kwargs)

    train_dataset = Global_label(split = "train", remarks_file = args.remarks, human = args.human)
    train_labels  = np.asarray(train_dataset.target).astype(int)
    train_sampler = DualSampler(dataset = train_dataset, batch_size = args.batch_size, labels = train_labels, sampling_rate = args.sampling_rate, shuffle = True)
    train_loader  = DataLoader(train_dataset, batch_size = args.batch_size, sampler = train_sampler, num_workers = 8, pin_memory = True, collate_fn = custom_collate_fn)
    val_dataset   = Global_label(split = "val", remarks_file = args.remarks, human = args.human)
    val_loader    = DataLoader(val_dataset, **test_kwargs, collate_fn = custom_collate_fn)

    pt_ckpt_path = args.prev_ckpt
    model        = building_model().to(device)
    checkpoint   = torch.load(pt_ckpt_path, map_location = device)
    model.load_state_dict(checkpoint["model_state_dict"], strict = True)
    print("Loaded Stage 1 checkpoint")

    num_positive = int(np.sum(train_labels == 1))
    pauc_loss    = pAUC_CVaR_Loss(data_len = len(train_dataset), pos_len = num_positive, beta = args.beta, eta = args.eta, margin = args.margin, surr_loss = "squared_hinge", device = device)
    optimizer    = SOPA(filter(lambda p: p.requires_grad, model.parameters()), loss_fn = pauc_loss, mode = "adam", lr = args.lr, weight_decay = args.weight_decay)

    roc_lst, tar_far_103_lst, tar_far_102_lst, brier_score_lst, logloss_lst, ece_lst, pauc_03_lst, pauc_02_lst = list(), list(), list(), list(), list(), list(), list(), list()
    print("Pretrained ckpt performance")
    pauc_02, pauc_03, tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run = test(model, val_loader, device, 0)

    for epoch in range(1, args.epochs + 1):
        print(f"running epoch------ {epoch}")
        avg_step_loss                                                                                       = train(model, train_loader, device, optimizer, pauc_loss)
        pauc_02, pauc_03, tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run = test(model, val_loader, device, epoch)

        print(f"AUC for {epoch}: {auc_value}")
        print(f"TAR@FAR=0.3 for {epoch}: {tar_at_far_103}")
        print(f"TAR@FAR=0.2 for {epoch}: {tar_at_far_102}")
        print(f"Brier Score for {epoch}: {brier_score_run}")
        print(f"LogLoss for {epoch}: {log_loss_run}")
        print(f"ECE for {epoch}: {ece_run}")
        print(f"pauc 0.2 for {epoch}: {pauc_02}")
        print(f"pauc 0.3 for {epoch}: {pauc_03}")

        is_best_auc     = len(roc_lst) == 0 or auc_value > max(roc_lst)
        is_best_tar03   = len(tar_far_103_lst) == 0 or tar_at_far_103 > max(tar_far_103_lst)
        is_best_tar02   = len(tar_far_102_lst) == 0 or tar_at_far_102 > max(tar_far_102_lst)
        is_best_brier   = len(brier_score_lst) == 0 or brier_score_run < min(brier_score_lst)
        is_best_logloss = len(logloss_lst) == 0 or log_loss_run < min(logloss_lst)
        is_best_ece     = len(ece_lst) == 0 or ece_run < min(ece_lst)
        is_best_pauc_03 = len(pauc_03_lst) == 0 or pauc_03 > max(pauc_03_lst)
        is_best_pauc_02 = len(pauc_02_lst) == 0 or pauc_02 > max(pauc_02_lst)

        if is_best_auc or is_best_tar03 or is_best_tar02 or is_best_brier or is_best_logloss or is_best_ece or is_best_pauc_03 or is_best_pauc_02:
            checkpoint = {"epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "beta": args.beta,
                            "eta": args.eta,
                            "margin": args.margin,
                            "sampling_rate": args.sampling_rate,
                            "init_lr": args.lr,
                            "train_bs": args.batch_size,
                            "train_remarks": args.remarks,
                            "metrics": {"auc": auc_value, "tar_far_03": tar_at_far_103, "tar_far_02": tar_at_far_102, "pAUC0.3": pauc_03, "pAUC0.2": pauc_02, "Brier Score": brier_score_run, "LogLoss": log_loss_run, "ECE": ece_run},
                            "args": vars(args)}
            torch.save(checkpoint, os.path.join(checkpoint_save_path, f"lr_{args.lr}_bs_{args.batch_size}_{epoch}_{auc_value:.4f}_{tar_at_far_103:.4f}_{tar_at_far_102:.4f}_{pauc_03:.4f}.pt"))
            print(f"Saved checkpoint")
        
        roc_lst.append(auc_value)
        tar_far_103_lst.append(tar_at_far_103)
        tar_far_102_lst.append(tar_at_far_102)
        brier_score_lst.append(brier_score_run)
        logloss_lst.append(log_loss_run)
        ece_lst.append(ece_run)
        pauc_02_lst.append(pauc_02)
        pauc_03_lst.append(pauc_03)

    print(f"Highest AUC at epoch {roc_lst.index(max(roc_lst)) + 1} epoch with ROC = {max(roc_lst)}")
    print(f"Highest TAR@FAR=0.3 at epoch {tar_far_103_lst.index(max(tar_far_103_lst)) + 1} epoch with TAR = {max(tar_far_103_lst)}")
    print(f"Highest TAR@FAR=0.2 at epoch {tar_far_102_lst.index(max(tar_far_102_lst)) + 1} epoch with TAR = {max(tar_far_102_lst)}")
    print(f"Lowest Brier Score at epoch {brier_score_lst.index(min(brier_score_lst)) + 1} epoch with score = {min(brier_score_lst)}")
    print(f"Lowest LogLoss Score at epoch {logloss_lst.index(min(logloss_lst)) + 1} epoch with score = {min(logloss_lst)}")
    print(f"Lowest ECE at epoch {ece_lst.index(min(ece_lst)) + 1} epoch with ECE = {min(ece_lst)}")
    print(f"Highest pauc 0.2 at epoch {pauc_02_lst.index(max(pauc_02_lst)) + 1} epoch with pAUC = {max(pauc_02_lst)}")
    print(f"Highest pauc 0.3 at epoch {pauc_03_lst.index(max(pauc_03_lst)) + 1} epoch with pAUC = {max(pauc_03_lst)}")

if __name__ == '__main__':
    main()