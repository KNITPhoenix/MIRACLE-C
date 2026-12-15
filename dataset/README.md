# Dataset schema, cohort definitions and access restrictions

Clinical source data originate from Roswell Park Comprehensive Cancer Center and cannot be published. This directory provides **schemas, not the underlying clinical cohort**.

- `clinical_features.json`: exact ordered list of **17** numeric/categorical clinical model inputs.
- `radiomics_features.json`: exact ordered list of **113** CT derived radiomics input fields.
- `complications_list.json`: source composite PPC endpoint constituent definitions.
- `cohort_table_calculation.py`: cohort summary table computations.

## Required split CSV format

Each case occupies one row. `Record` is a unique case identifier and `Target` is the **binary PPC endpoint** (0/1). All 17 clinical columns must be present with exactly the spellings and order in `clinical_features.json`. The held-out study split uses 2694 train / 200 validation / 200 test. Validation and test splits were outcome enriched. Splits must be patient disjoint. The real patient IDs are never distributed publicly.

## Preprocessing and leakage protection

As described in the manuscript, continuous clinical scaling and radiomic standardization are fitted **only on training patients**, then applied unchanged to validation and test split. Categorical input coding follows the original source dataset. Do not fit preprocessing on the outcome enriched test split.

## Remark embeddings

For the trained model, frozen BioClinical ModernBERT-large's pooled remark vector is 1024 dimensional, stored as `remark_embeddings/{train,val,test}/{dsr1_32b,llama,openbiollm}/<Record>.pt`. These are **restricted patient derived vectors** in the real study.

## Public synthetic example

See `synthetic_examples/` as provided synthetic examples. It provides numeric fake CSV rows and fake embeddings to test interfaces only. There are no real radiomics, CT scans, patient remarks or clinical outcome patterns. Results on the synthetic sample must never be compared to manuscript metrics.