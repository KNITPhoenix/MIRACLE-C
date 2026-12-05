import json
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.init
import torch.nn.functional as F
from libauc.losses import pAUCLoss

class MMCE(nn.Module):
    def __init__(self, bandwidth = 0.4, squared = False):
        super().__init__()
        self.bandwidth = bandwidth
        self.squared   = squared
        self.eps       = 1e-12
    def forward(self, probs, targets):
        probs          = probs.reshape(-1)
        targets        = targets.float().reshape(-1)
        probs          = probs.clamp(min=self.eps, max=1.0 - self.eps)
        residual       = targets - probs
        distance       = torch.abs(probs[:, None] - probs[None, :])
        kernel         = torch.exp(-distance / self.bandwidth) # Laplacian kernel from MMCE paper
        residual_outer = (residual[:, None] * residual[None, :])
        mmce_squared   = (residual_outer * kernel).mean()
        mmce_squared   = torch.clamp(mmce_squared, min=0.0)
        if self.squared:
            return mmce_squared
        return torch.sqrt(mmce_squared + self.eps)

class Composite_loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.probabilistic_loss    = nn.BCEWithLogitsLoss()
        self.calibration_objective = MMCE(bandwidth = 0.4, squared = False)
    def forward(self, logits, targets, lambda_mmce):
        logits   = logits.squeeze(-1)
        targets  = targets.float()
        loss_bce = self.probabilistic_loss(logits, targets)

        if lambda_mmce == 0: # Stage 1
            return loss_bce
        else: # Stage 3
            probs     = torch.sigmoid(logits)
            loss_mmce = self.calibration_objective(probs, targets)
            return loss_bce + (lambda_mmce * loss_mmce)