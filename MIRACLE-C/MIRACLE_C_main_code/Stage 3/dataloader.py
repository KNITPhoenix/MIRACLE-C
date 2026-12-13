import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sampler import Custom_sampler
import json
from tqdm import tqdm

class Global_label(Dataset):
    def __init__(self, split, remarks_file, human = False):
        self.split        = split
        self.remarks_file = remarks_file
        self.human        = human
        self.remark_dir   = f"Path to pre-computed remark embeddings folder/{self.split}/{self.remarks_file}"
        with open("Path to clinical features", "r") as js:
            self.clinical_features = json.load(js)['clinical_features']
        with open("Path to complications list", "r") as js:
            self.complications_lst = json.load(js)['complications']
        if self.split == "train":
            self.clinical_data     = pd.read_csv("Training split for clinical csv")
            self.record_ids        = self.clinical_data['Record'].values.tolist()
            self.clinical_data_inp = self.clinical_data[self.clinical_features].values.tolist()
            self.target            = self.clinical_data['Target'].values.tolist()
            self.radio_data_inp    = self.clinical_data[[col for col in self.clinical_data if col not in self.clinical_features and col not in self.complications_lst and col not in ['Record', 'Target']]].values.tolist()
        elif self.split == "val":
            self.clinical_data     = pd.read_csv("Validation split for clinical csv")
            self.record_ids        = self.clinical_data['Record'].values.tolist()
            self.clinical_data_inp = self.clinical_data[self.clinical_features].values.tolist()
            self.target            = self.clinical_data['Target'].values.tolist()
            self.radio_data_inp    = self.clinical_data[[col for col in self.clinical_data if col not in self.clinical_features and col not in self.complications_lst and col not in ['Record', 'Target']]].values.tolist()
        else:
            self.clinical_data     = pd.read_csv("Test split for clinical csv")
            self.record_ids        = self.clinical_data['Record'].values.tolist()
            self.clinical_data_inp = self.clinical_data[self.clinical_features].values.tolist()
            self.target            = self.clinical_data['Target'].values.tolist()
            self.radio_data_inp    = self.clinical_data[[col for col in self.clinical_data if col not in self.clinical_features and col not in self.complications_lst and col not in ['Record', 'Target']]].values.tolist()
    def __len__(self):
        return self.clinical_data.shape[0]
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        if self.split == 'train':
            clinical_data  = torch.tensor(self.clinical_data_inp[idx], dtype=torch.float32)
            radiology_data = torch.tensor(self.radio_data_inp[idx], dtype=torch.float32)
            target_data    = torch.tensor(self.target[idx], dtype=torch.float32)
            record_id      = self.record_ids[idx]
            remark         = torch.load(f"{self.remark_dir}/{str(record_id)}.pt")
        elif self.split == 'val':
            clinical_data  = torch.tensor(self.clinical_data_inp[idx], dtype=torch.float32)
            radiology_data = torch.tensor(self.radio_data_inp[idx], dtype=torch.float32)
            target_data    = torch.tensor(self.target[idx], dtype=torch.float32)
            record_id      = self.record_ids[idx]
            remark         = torch.load(f"{self.remark_dir}/{str(record_id)}.pt")
        else:
            clinical_data  = torch.tensor(self.clinical_data_inp[idx], dtype=torch.float32)
            radiology_data = torch.tensor(self.radio_data_inp[idx], dtype=torch.float32)
            target_data    = torch.tensor(self.target[idx], dtype=torch.float32)
            record_id      = self.record_ids[idx]
            remark         = torch.load(f"{self.remark_dir}/{str(record_id)}.pt")
        return clinical_data, radiology_data, remark, target_data, idx, str(record_id)