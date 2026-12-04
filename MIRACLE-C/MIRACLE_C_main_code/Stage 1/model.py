import os, math
from tqdm import tqdm
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

class encode_remark_proj(nn.Module):
    def __init__(self, input_dim = 1024, out_dim = 768):
        super(encode_remark_proj, self).__init__()
        self.fc1     = nn.Linear(input_dim, out_dim)
        self.dropout = nn.Dropout(0.3)
    def forward(self, embeddings):
        embeddings = self.fc1(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class Clinical_MLP(nn.Module):
    def __init__(self, input_dim=17, hidden_dim=256, embed_dim=768):
        super(Clinical_MLP, self).__init__()
        self.fc1     = nn.Sequential(nn.Linear(input_dim, hidden_dim // 4),
                                    nn.ReLU(),
                                    nn.Linear(hidden_dim // 4, hidden_dim // 2),
                                    nn.ReLU(),
                                    nn.Linear(hidden_dim // 2, hidden_dim))
        self.bn1     = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc2     = nn.Linear(hidden_dim, embed_dim)
    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class Radiology_MLP(nn.Module):
    def __init__(self, input_dim=113, hidden_dim=256, output_dim=768):
        super(Radiology_MLP, self).__init__()
        self.fc1     = nn.Linear(input_dim, hidden_dim)
        self.bn1     = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc2     = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.fc1(x)), 0.1)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class AdaptiveFusionGate(nn.Module):
    def __init__(self, embed_dim, gate_hidden_dim, dropout_p):
        super().__init__()
        self.fusion_gate = nn.Sequential(nn.Linear(embed_dim * 3, gate_hidden_dim),
                                        nn.ReLU(),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(gate_hidden_dim, 3))
    def forward(self, clinical_embed, radiomic_embed, remark_embed):
        gate_input     = torch.cat([clinical_embed, radiomic_embed, remark_embed], dim=1)
        fusion_weights = torch.sigmoid(self.fusion_gate(gate_input))
        alpha_c        = fusion_weights[:, 0:1]
        alpha_r        = fusion_weights[:, 1:2]
        alpha_m        = fusion_weights[:, 2:3]
        combined_embed = torch.cat([alpha_c * clinical_embed, alpha_r * radiomic_embed, alpha_m * remark_embed], dim = 1)
        return combined_embed, fusion_weights

class MIRACLE_C(nn.Module):
    def __init__(self, clinical_encoder, radiology_mlp, remark_encoder, hidden_dim=256, num_classes=1):
        super().__init__()
        self.mlp1            = clinical_encoder
        self.mlp2            = radiology_mlp
        self.mlp3            = remark_encoder
        self.clinical_norm   = nn.LayerNorm(768)
        self.radio_norm      = nn.LayerNorm(768)
        self.remark_norm     = nn.LayerNorm(768)
        self.gated_fusion    = AdaptiveFusionGate(768, 256, 0.2)
        self.embedding_layer = nn.Sequential(nn.Linear(2304, 768),
                                            nn.LayerNorm(768),
                                            nn.ReLU(),
                                            nn.Dropout(0.3),
                                            nn.Linear(768, hidden_dim),
                                            nn.ReLU(),
                                            nn.Dropout(0.2))
        self.classifier      = nn.Linear(hidden_dim, num_classes)
    def forward(self, inp):
        clinical_data, radiology_data, remark = inp
        clinical_embed                        = self.clinical_norm(self.mlp1(clinical_data))
        radiomic_embed                        = self.radio_norm(self.mlp2(radiology_data))
        remark_embed                          = self.remark_norm(self.mlp3(remark))
        combined_embed, _                     = self.gated_fusion(clinical_embed, radiomic_embed, remark_embed)
        embedding                             = self.embedding_layer(combined_embed)
        logits                                = self.classifier(embedding)
        return logits

def building_model():
    clinical_encoder  = Clinical_MLP()
    radiology_encoder = Radiology_MLP()
    remark_encoder    = encode_remark_proj()
    model             = MIRACLE_C(clinical_encoder, radiology_encoder, remark_encoder)
    return model