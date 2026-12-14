import json
import pandas as pd

def making_prob_dict(old_prob_path, temp_prob_path, platt_prob_path, beta_prob_path, miracle_c_ds):
    prob_dict, gt_lst = dict(), list()
    with open(old_prob_path, "r") as js:
        old_probs_gt = json.load(js)
    for label in old_probs_gt:
        with open(old_probs_gt[label], "r") as js:
            label_probs = json.load(js)
        prob_dict[label] = label_probs['y_pred_proba']
    
    with open(beta_prob_path, "r") as js:
        beta_probs_gt = json.load(js)
    for label in beta_probs_gt:
        if "MIRACLE" in label:
            with open(beta_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_beta"] = label_probs['y_pred_proba']
    
    with open(platt_prob_path, "r") as js:
        platt_probs_gt = json.load(js)
    for label in platt_probs_gt:
        if "MIRACLE" in label:
            with open(platt_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_platt"] = label_probs['y_pred_proba']
    
    with open(temp_prob_path, "r") as js:
        temp_probs_gt = json.load(js)
    for label in temp_probs_gt:
        if "MIRACLE" in label:
            with open(temp_probs_gt[label], "r") as js:
                label_probs = json.load(js)
            prob_dict[label+"_temp"] = label_probs['y_pred_proba']
    
    for file in [miracle_c_ds]:
        with open(file, "r") as js:
            label_probs = json.load(js)
        label            = 'MIRACLE_C'
        prob_dict[label] = label_probs['y_pred_proba']
        gt_lst           = label_probs['y_test']
    return gt_lst, prob_dict

if __name__ == "__main__":
    with open("data/clinical_features.json", "r") as js:
        features_to_get = json.load(js)['clinical_features']
    miracle_parent_data_test = pd.read_csv("Path to raw test data CSV")
    considering_df           = miracle_parent_data_test[features_to_get]
    df_encoded               = considering_df.copy()
    with open("data/global_vocab.json", "r") as js:
        categorical_code     = json.load(js)['global_vocab']
    code_dict = dict()
    for cols in categorical_code:
        if cols.split(":")[0] in code_dict.keys():
            code_dict[cols.split(":")[0]][cols.split(":")[2]] = categorical_code[cols]
        else:
            code_dict[cols.split(":")[0]] = dict()
            code_dict[cols.split(":")[0]][cols.split(":")[2]] = categorical_code[cols]
    for col, mapping in code_dict.items():
        df_encoded[col] = df_encoded[col].replace(mapping)
    for col in code_dict:
        print(df_encoded[col].unique())
    df_encoded.to_csv("Saving encoded clinical test data CSV", index = False)

    old_prob_path            = "Path to ML and original MIRACLE variant probabilities on test set"
    temp_prob_path           = "Path to Temperature scaling over logits MIRACLE variant probabilities on test set"
    platt_prob_path          = "Path to Platt scaling MIRACLE variant probabilities on test set"
    beta_prob_path           = "Path to Beta calibrated MIRACLE variant probabilities on test set"
    miracle_c_ds             = "Path to MIRACLE-C probabilities on test set"
    gt_lst, prob_dict        = making_prob_dict(old_prob_path, temp_prob_path, platt_prob_path, beta_prob_path, miracle_c_ds)
    aligned_prediction_csv   = pd.DataFrame({"patient_id": miracle_parent_data_test['Record'].tolist(), "y_true": gt_lst, 
                                            "MIRACLE_C": prob_dict['MIRACLE_C'], 'LR': prob_dict['LR'], 'MIRACLE_DS': prob_dict['MIRACLE_DS'], 'MIRACLE_Llama': prob_dict['MIRACLE_Llama'], 
                                            'MIRACLE_openbio': prob_dict['MIRACLE_openbio'], 'MIRACLE_DS_beta': prob_dict['MIRACLE_DS_beta'], 'GBC': prob_dict['GBC'], "RFC": prob_dict['RFC'], 
                                            'MIRACLE_llama_beta': prob_dict['MIRACLE_Llama_beta'], 'MIRACLE_openbio_beta': prob_dict['MIRACLE_openbio_beta']})
    aligned_prediction_csv.to_csv("data/aligned_prediction_csv.csv", index = False)
    miracle_parent_data_test.to_csv("data/test_clinical_metadata.csv", index = False)