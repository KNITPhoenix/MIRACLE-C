import os, math
from tqdm import tqdm
import torch
from torch import Tensor
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn.init as nn_init
import zero
from huggingface_hub import login
from huggingface_hub import InferenceClient
from transformers import AutoTokenizer, AutoModel
from dataloader import Global_label
login(token = "HF access token here...")

class encode_remark(nn.Module):
    def __init__(self):
        super(encode_remark, self).__init__()
        self.model_name = "thomas-sounack/BioClinical-ModernBERT-large"
        self.tokenizer  = AutoTokenizer.from_pretrained(self.model_name, cache_dir="")
        self.model      = AutoModel.from_pretrained(self.model_name, cache_dir="")
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    def mean_pooling(self, hidden_states, attention_mask):
        mask       = attention_mask.unsqueeze(-1).type_as(hidden_states)
        embeddings = ((hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9))
        return embeddings
    def forward(self, remarks):
        inputs = self.tokenizer(remarks, return_tensors="pt", truncation=True, padding=True, max_length=1024)
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs       = self.model(**inputs)
            hidden_states = outputs.last_hidden_state
            embeddings    = self.mean_pooling(hidden_states, inputs["attention_mask"])
        return embeddings.float().detach().cpu()

def custom_collate_fn(batch):
    clinical_batch  = torch.stack([item[0] for item in batch], dim=0)
    radiology_batch = torch.stack([item[1] for item in batch], dim=0)
    target_batch    = torch.stack([item[3] for item in batch], dim=0)
    remarks_batch   = [item[2] for item in batch]
    index_batch     = torch.tensor([item[4] for item in batch], dtype=torch.long)
    record_batch    = [item[5] for item in batch]
    return clinical_batch, radiology_batch, remarks_batch, target_batch, index_batch, record_batch

if __name__ == "__main__":
    remarks      = "dsr1_32b"
    nlp_encoder  = encode_remark().to(torch.device('cuda'))
    for eval_mode in ['train', 'val', 'test']:
        print(f"Calculating for {eval_mode}")
        path_to_save = f"Path to saving directory/{eval_mode}/{remarks}"
        dataset      = Global_label(split = eval_mode, remarks_file = remarks)
        loader       = DataLoader(dataset, batch_size = 128, shuffle = False, num_workers = 16, pin_memory = True, collate_fn = custom_collate_fn)
        with torch.no_grad():
            for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, record_batch) in enumerate(pbar := tqdm(loader)):
                embeddings = nlp_encoder(remark)
                for embedding, filename in zip(embeddings, record_batch):
                    torch.save(embedding, f"{path_to_save}/{str(filename)}.pt")
    print("Done for dsr1_32b...................................................................")

    remarks      = "llama"
    nlp_encoder  = encode_remark().to(torch.device('cuda'))
    for eval_mode in ['train', 'val', 'test']:
        print(f"Calculating for {eval_mode}")
        path_to_save = f"Path to saving directory/{eval_mode}/{remarks}"
        dataset      = Global_label(split = eval_mode, remarks_file = remarks)
        loader       = DataLoader(dataset, batch_size = 128, shuffle = False, num_workers = 16, pin_memory = True, collate_fn = custom_collate_fn)
        with torch.no_grad():
            for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, record_batch) in enumerate(pbar := tqdm(loader)):
                embeddings = nlp_encoder(remark)
                for embedding, filename in zip(embeddings, record_batch):
                    torch.save(embedding, f"{path_to_save}/{str(filename)}.pt")
    print("Done for llama...................................................................")

    remarks      = "openbiollm"
    nlp_encoder  = encode_remark().to(torch.device('cuda'))
    for eval_mode in ['train', 'val', 'test']:
        print(f"Calculating for {eval_mode}")
        path_to_save = f"Path to saving directory/{eval_mode}/{remarks}"
        dataset      = Global_label(split = eval_mode, remarks_file = remarks)
        loader       = DataLoader(dataset, batch_size = 128, shuffle = False, num_workers = 16, pin_memory = True, collate_fn = custom_collate_fn)
        with torch.no_grad():
            for batch_idx, (clinical_data, radiology_data, remark, target_data, idx_batch, record_batch) in enumerate(pbar := tqdm(loader)):
                embeddings = nlp_encoder(remark)
                for embedding, filename in zip(embeddings, record_batch):
                    torch.save(embedding, f"{path_to_save}/{str(filename)}.pt")
    print("Done for openbiollm...................................................................")