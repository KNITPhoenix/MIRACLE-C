import os, json, argparse, random, torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, log_loss
import plotly.express as px
from model import MIRACLE_C, building_model
from loss import Composite_loss
from dataloader import Global_label
from sampler import Custom_sampler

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
        bin_summary.append({
            "bin": str(bin_name),
            "n": n_bin,
            "mean_predicted_probability": confidence,
            "observed_event_rate": accuracy,
            "absolute_gap": gap,
            "weighted_gap": weight * gap
        })
    return round(ece, 4)

def custom_collate_fn(batch):
    clinical_batch  = torch.stack([item[0] for item in batch], dim=0)
    radiology_batch = torch.stack([item[1] for item in batch], dim=0)
    target_batch    = torch.stack([item[3] for item in batch], dim=0)
    remarks_batch   = torch.stack([item[2] for item in batch], dim=0)
    index_batch     = torch.tensor([item[4] for item in batch], dtype=torch.long)
    return clinical_batch, radiology_batch, remarks_batch, target_batch, index_batch

def train(args, model, train_loader, device, optimizer, loss_fn):
    model.train()
    steploss = list()
    for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch) in enumerate(pbar := tqdm(train_loader)):
        clinical_data, radiology_data, target_data, remark = clinical_data.to(device, non_blocking=True), radiology_data.to(device, non_blocking=True), target_data.to(device, non_blocking=True), remark.to(device, non_blocking=True)
        optimizer.zero_grad()
        pred_logit = model((clinical_data, radiology_data, remark))
        loss       = loss_fn(pred_logit, target_data, 0)
        loss.backward()
        optimizer.step()
        steploss.append(loss.item())
        pbar.set_description(f"Loss {loss.item()}")
    return sum(steploss)/len(steploss)

def test(model, test_loader, device, epoch):
    model.eval()
    all_targets, all_probs = list(), list()
    with torch.no_grad():
        for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch) in enumerate(pbar := tqdm(test_loader)):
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
    return tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run

def main():
    parser = argparse.ArgumentParser(description='arguments for MIRACLE')
    parser.add_argument('-r', '--remarks', type=str, default='', help='remarks file')
    parser.add_argument('-hum', '--human', action='store_true', default=False)
    parser.add_argument('-bs', '--batch_size', type=int, default=128, help='batch size for training')
    parser.add_argument('-tbs', '--test_batch_size', type=int, default=200, help='batch size for testing')
    parser.add_argument('-e', '--epochs', type=int, default=70, help='Epochs')
    parser.add_argument('-lr', '--lr', type=float, default=0.0007, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='Learning rate step gamma')
    parser.add_argument('--model_name', type=str, default=str(), help='model name')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='weight decay for optimizer')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
    args = parser.parse_args()

    checkpoint_save_path = f"/scratch/sh57680/npj_data/checkpoints/new_model_sigmoid/stage1/{args.model_name}"
    os.makedirs(f"{checkpoint_save_path}", exist_ok=True)
    use_cuda       = not args.no_cuda and torch.cuda.is_available()
    device         = torch.device("cuda" if use_cuda else "cpu")
    # train_kwargs = {'batch_size': args.batch_size, 'shuffle': True}
    test_kwargs    = {'batch_size': args.test_batch_size, 'shuffle': False}
    if use_cuda:
        cuda_kwargs = {'num_workers': 8, 'pin_memory': True}
        # train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    train_dataset = Global_label(split = "train", remarks_file = args.remarks, human = args.human)
    train_batch_s = Custom_sampler(train_dataset.target, args.batch_size, drop_last = True)
    val_dataset   = Global_label(split = "val", remarks_file = args.remarks, human = args.human)
    train_loader  = DataLoader(train_dataset, batch_sampler = train_batch_s, num_workers = 8, pin_memory = True, collate_fn = custom_collate_fn)
    val_loader    = DataLoader(val_dataset, **test_kwargs, collate_fn = custom_collate_fn)

    model     = building_model()
    model.to(device)
    
    loss_fn   = Composite_loss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    # scheduler = MultiStepLR(optimizer, milestones=[1, 11, 22, 33, 44], gamma = args.gamma)
    # scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=3, min_lr=1e-6)

    roc_lst, tar_far_103_lst, tar_far_102_lst, brier_score_lst, logloss_lst, ece_lst = list(), list(), list(), list(), list(), list()
    print("For Epoch 0.................")
    tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run = test(model, val_loader, device, 0)
    # log_writer.add_scalar('AUC/epoch',auc_value,0)
    # log_writer.add_scalar('LR/epoch',optimizer.param_groups[0]["lr"],0)
    # log_writer.add_scalar('TAR@FAR0.2/epoch',tar_at_far_102,0)
    # log_writer.add_scalar('TAR@FAR0.3/epoch',tar_at_far_103,0)
    # log_writer.add_scalar('Brier Score/epoch',brier_score_run,0)
    # log_writer.add_scalar('LogLoss/epoch',log_loss_run,0)
    # log_writer.add_scalar('ECE/epoch',ece_run,0)

    for epoch in range(1, args.epochs + 1):
        print(f"running epoch------ {epoch}")
        avg_step_loss = train(args, model, train_loader, device, optimizer, loss_fn)
        
        # evaluation
        tar_at_far_102, tar_at_far_103, auc_value, brier_score_run, log_loss_run, ece_run = test(model, val_loader, device, epoch)

        print(f"AUC for {epoch}: {auc_value}")
        print(f"TAR@FAR=0.3 for {epoch}: {tar_at_far_103}")
        print(f"TAR@FAR=0.2 for {epoch}: {tar_at_far_102}")
        print(f"Brier Score for {epoch}: {brier_score_run}")
        print(f"LogLoss for {epoch}: {log_loss_run}")
        print(f"ECE for {epoch}: {ece_run}")

        # log_writer.add_scalar('AUC/epoch', auc_value, epoch)
        # log_writer.add_scalar('LR/epoch', optimizer.param_groups[0]["lr"], epoch)
        # log_writer.add_scalar('TAR@FAR0.2/epoch', tar_at_far_102, epoch)
        # log_writer.add_scalar('TAR@FAR0.3/epoch', tar_at_far_103, epoch)
        # log_writer.add_scalar('AvgLoss/epoch', avg_step_loss, epoch)
        # log_writer.add_scalar('Brier Score/epoch', brier_score_run, epoch)
        # log_writer.add_scalar('LogLoss/epoch', log_loss_run, epoch)
        # log_writer.add_scalar('ECE/epoch', ece_run, epoch)

        # scheduler.step(log_loss_run)

        is_best_auc     = len(roc_lst) == 0 or auc_value > max(roc_lst)
        is_best_tar03   = len(tar_far_103_lst) == 0 or tar_at_far_103 > max(tar_far_103_lst)
        is_best_tar02   = len(tar_far_102_lst) == 0 or tar_at_far_102 > max(tar_far_102_lst)
        is_best_brier   = len(brier_score_lst) == 0 or brier_score_run < min(brier_score_lst)
        is_best_logloss = len(logloss_lst) == 0 or log_loss_run < min(logloss_lst)
        is_best_ece     = len(ece_lst) == 0 or ece_run < min(ece_lst)

        if is_best_auc or is_best_tar03 or is_best_tar02 or is_best_brier or is_best_logloss or is_best_ece:
            checkpoint = {"epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            # "scheduler_state_dict": scheduler.state_dict(),
                            "init_lr": args.lr,
                            "train_bs": args.batch_size,
                            "train_remarks": args.remarks,
                            "metrics": {"auc": auc_value, "tar_far_03": tar_at_far_103, "tar_far_02": tar_at_far_102, "Brier Score": brier_score_run, "LogLoss": log_loss_run, "ECE": ece_run},
                            "args": vars(args)}
            torch.save(checkpoint, os.path.join(checkpoint_save_path, f"lr_{args.lr}_bs_{args.batch_size}_{epoch}_{auc_value:.4f}_{tar_at_far_103:.4f}_{tar_at_far_102:.4f}.pt"))
            print(f"Saved checkpoint")
        
        roc_lst.append(auc_value)
        tar_far_103_lst.append(tar_at_far_103)
        tar_far_102_lst.append(tar_at_far_102)
        brier_score_lst.append(brier_score_run)
        logloss_lst.append(log_loss_run)
        ece_lst.append(ece_run)

    # log_writer.close()
    print(f"Highest AUC at epoch {roc_lst.index(max(roc_lst)) + 1} epoch with ROC = {max(roc_lst)}")
    print(f"Highest TAR@FAR=0.3 at epoch {tar_far_103_lst.index(max(tar_far_103_lst)) + 1} epoch with TAR = {max(tar_far_103_lst)}")
    print(f"Highest TAR@FAR=0.2 at epoch {tar_far_102_lst.index(max(tar_far_102_lst)) + 1} epoch with TAR = {max(tar_far_102_lst)}")
    print(f"Lowest Brier Score at epoch {brier_score_lst.index(min(brier_score_lst)) + 1} epoch with score = {min(brier_score_lst)}")
    print(f"Lowest LogLoss Score at epoch {logloss_lst.index(min(logloss_lst)) + 1} epoch with score = {min(logloss_lst)}")
    print(f"Lowest ECE at epoch {ece_lst.index(min(ece_lst)) + 1} epoch with ECE = {min(ece_lst)}")

if __name__ == '__main__':
    main()