# MIRACLE-C: end-to-end research workflow

This directory contains `precompute_remark.py`, `text_remark_dataloader.py` and Stages 1, 2 and 3. The source requires author defined local data/checkpoint paths. These are intentional installation variables, not defaults that work without editing. The study's actual inputs are confidential and not provided here.

## 1. Data prerequisites

`Stage {1,2,3}/dataloader.py` expects an authorized CSV for each split with `Record`, `Target`, 17 clinical features and exactly 113 ordered radiomics features (see `../../dataset/`). It also expects an embedding tensor `{root}/{split}/{remark_source}/{Record}.pt` of shape `(1024,)`. The collate function assembles batches of `(B,17)`, `(B,113)`, `(B,1024)`, labels, row indices and record IDs.

### Required local substitutions

- `"Path to clinical features"` → absolute/relative path to `dataset/clinical_features.json`.
- `"Path to complications list"` → path to `dataset/complications_list.json`.
- Three CSV placeholders → authorized train/validation/test paths.
- `"Path to pre-computed remark embeddings folder"` → root that contains `train/`, `val/`, `test/`.
- The stage checkpoint output placeholders → an existing writeable local directory.
- Stage inference `"Path to downloaded checkpoint"` → actual final checkpoint file provided in each stage.

These strings must be replaced locally before running the scripts.

## 2. Embeddings

[`precompute_remark.py`](precompute_remark.py/) uses a frozen `thomas-sounack/BioClinical-ModernBERT-large` model and masked mean pooling, producing 1024 dimensional embeddings. Input must be **raw text strings**. Verify the `text_remark_dataloader.py` source actually yields text rather than loading `.pt` embeddings before executing this workflow. The script currently contains a placeholder Hugging Face token and cache path, which must be populated before running this.

## 3. Training in sequence

From each stage directory, after local path setup:

```bash
cd 'MIRACLE-C/MIRACLE_C_main_code/Stage 1'
python train.py --remarks dsr1_32b --batch_size 128 --epochs 70 --lr 0.0007 --weight_decay 0.0005 --model_name stage1

cd '../Stage 2'
python train.py --prev_ckpt /LOCAL/PATH/STAGE1.ckpt --remarks dsr1_32b --batch_size 128 --epochs 15 --beta 0.3 --eta 0.7 --margin 0.2 --model_name stage2

cd '../Stage 3'
python train.py --prev_ckpt /LOCAL/PATH/STAGE2.ckpt --remarks dsr1_32b --batch_size 128 --epochs 25 --cali_loss_weight 50 --bandwidth 0.4 --enc_lr 0.00003 --head_lr 0.0003 --weight_decay 0.0001 --model_name stage3
```

## 4. Evaluation

For final inference, edit `Stage 3/inference.py`'s checkpoint placeholder and run `python inference.py --remarks dsr1_32b` from `Stage 3/`. The script reports held-out AUROC, TPR at FPR of 0.20 and 0.30 and prevalence weighted Brier/NLL/ECE. The evaluation code's default target PPC prevalence `812/3094` is a study specific assumption, not the observed event proportion in the enriched test split.

## 5. Checkpoint notes

Stage specific READMEs contain external download links. Fake sample data can validate workflow but cannot reproduce published results.

## Original manuscript ablation result tables

In the same codebase, we conducted 3 ablations:

- Effect of Multi-Stage Training

| Training Stage | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 80.09 | 70.09 | 76.64 | **0.0306** | 0.1513 | 0.4589 |
| Stage 2 | 81.28 | **76.64** | 82.24 | 0.1102 | 0.1745 | 0.5107 |
| Stage 3 | **82.85** | **76.64** | **85.05** | 0.0689 | **0.1495** | **0.4521** |

- Effect of MMCE in Stage 3

| Stage 3 Loss | AUC (%) ↑ | TPR@FPR=0.2 (%) ↑ | TPR@FPR=0.3 (%) ↑ | ECE ↓ | Brier Score ↓ | Log-Loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BCE only | 81.02 | 73.83 | 80.37 | 0.0953 | 0.1691 | 0.4959 |
| BCE + MMCE | **82.85** | **76.64** | **85.05** | **0.0689** | **0.1495** | **0.4521** |

> Download the trained Stage 3 (BCE only) checkpoint: [Stage 3 (BCE only)](https://drive.google.com/file/d/1iJE1uV6GNl1FZxljmG5WCA01MyQDEMho/view?usp=sharing)

- Cross-LLM remark substitution (DeepSeek, Llama, OpenBio) used **one fixed Stage 3 checkpoint**, not three retrained models and produced near-identical estimates. For full-precision numbers, see manuscript Supplementary Table 9.

> **Note:** ↑ indicates higher is better, and ↓ indicates lower is better.
> Bold values represent the best reported performance within each ablation study.

### Citation
Would like to thank BioClinical ModernBERT paper:

```
@misc{sounack2025bioclinicalmodernbertstateoftheartlongcontext,
      title={BioClinical ModernBERT: A State-of-the-Art Long-Context Encoder for Biomedical and Clinical NLP}, 
      author={Thomas Sounack and Joshua Davis and Brigitte Durieux and Antoine Chaffin and Tom J. Pollard and Eric Lehman and Alistair E. W. Johnson and Matthew McDermott and Tristan Naumann and Charlotta Lindvall},
      year={2025},
      eprint={2506.10896},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2506.10896}, 
}
```