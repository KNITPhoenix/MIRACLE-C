import pandas as pd

def demographics(df):
    def median_iqr(column):
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        median = values.median()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        return {"Median": round(median, 2),
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Formatted": f"{median:.2f} ({q1:.2f}–{q3:.2f})"}

    age_stats = median_iqr("Age")
    bmi_stats = median_iqr("BMI")

    # Gender counts and percentages
    gender = df["Gender"].astype("string").str.strip().str.lower()
    valid_gender = gender.isin(["male", "female"])
    total = valid_gender.sum()

    female_count = (gender == "female").sum()
    male_count = (gender == "male").sum()

    female_pct = 100 * female_count / total if total else 0
    male_pct = 100 * male_count / total if total else 0

    summary = pd.DataFrame({
        "Characteristic": [
            "Age, median (Q1–Q3)",
            "Age, IQR",
            "Female, n (%)",
            "Male, n (%)",
            "BMI, median (Q1–Q3)",
            "BMI, IQR"
        ],
        "Value": [
            age_stats["Formatted"],
            age_stats["IQR"],
            f"{female_count} ({female_pct:.2f}%)",
            f"{male_count} ({male_pct:.2f}%)",
            bmi_stats["Formatted"],
            bmi_stats["IQR"]
        ]
    })

    return summary

def pulmonary_fn(df):
    def median_iqr(column):
        values = pd.to_numeric(df[column], errors="coerce").dropna()

        if values.empty:
            return {"Formatted": "N/A", "IQR": float("nan")}

        median = values.median()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        return {
            "Median": round(median, 2),
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Formatted": f"{median:.2f} ({q1:.2f}–{q3:.2f})"
        }

    fev1_stats = median_iqr("FEV1 Predicted")
    dlco_stats = median_iqr("DLCO Predicted")
    pack_years_stats = median_iqr("Pack-Years Of Cigarette Use")

    # Smoking categories
    categories = [
        "Past smoker (stopped more than 1 month prior to operation)",
        "Current smoker",
        "Never smoked"
    ]

    smoking = df["Cigarette Smoking"].astype("string").str.strip().str.lower()
    valid_categories = [cat.lower() for cat in categories]

    # Denominator: patients with recognized smoking categories
    total = smoking.isin(valid_categories).sum()

    smoking_counts = [
        (smoking == category.lower()).sum()
        for category in categories
    ]

    smoking_percentages = [
        (count / total * 100) if total > 0 else 0
        for count in smoking_counts
    ]

    summary = pd.DataFrame({
        "Characteristic": [
            "FEV1 Predicted, median (Q1–Q3)",
            "FEV1 Predicted, IQR",
            "DLCO Predicted, median (Q1–Q3)",
            "DLCO Predicted, IQR",
            "Pack-Years, median (Q1–Q3)",
            "Pack-Years, IQR",
            "Past smoker, n (%)",
            "Current smoker, n (%)",
            "Never smoked, n (%)"
        ],
        "Value": [
            fev1_stats["Formatted"],
            fev1_stats["IQR"],
            dlco_stats["Formatted"],
            dlco_stats["IQR"],
            pack_years_stats["Formatted"],
            pack_years_stats["IQR"],
            *[
                f"{count} ({pct:.2f}%)"
                for count, pct in zip(smoking_counts, smoking_percentages)
            ]
        ]
    })

    return summary

def functional_status(df):
    results    = list()
    ecog       = pd.to_numeric(df["ECOG Score"].astype("string").str.extract(r"^\s*(\d+)")[0], errors="coerce")
    ecog_group = pd.Series(pd.NA, index=df.index, dtype="string")

    ecog_group.loc[ecog == 0] = "ECOG 0"
    ecog_group.loc[ecog == 1] = "ECOG 1"
    ecog_group.loc[ecog >= 2] = "ECOG ≥2"

    ecog_total = ecog_group.notna().sum()

    for category in ["ECOG 0", "ECOG 1", "ECOG ≥2"]:
        count = int((ecog_group == category).sum())
        percentage = (count / ecog_total * 100) if ecog_total else 0

        results.append({"Variable": "ECOG Score",
            "Category": category,
            "Count": count,
            "Percentage": round(percentage, 2),
            "N (%)": f"{count} ({percentage:.2f}%)"})

    # ---------------- ASA Classification ----------------
    asa = df["ASA Classification"].astype("string").str.strip().str.upper()

    asa_group = pd.Series(pd.NA, index=df.index, dtype="string")

    asa_group.loc[asa.isin(["I", "II"])] = "ASA I–II"
    asa_group.loc[asa == "III"] = "ASA III"
    asa_group.loc[asa.isin(["IV", "V"])] = "ASA IV–V"

    asa_total = asa_group.notna().sum()

    for category in ["ASA I–II", "ASA III", "ASA IV–V"]:
        count = int((asa_group == category).sum())
        percentage = (count / asa_total * 100) if asa_total else 0

        results.append({
            "Variable": "ASA Classification",
            "Category": category,
            "Count": count,
            "Percentage": round(percentage, 2),
            "N (%)": f"{count} ({percentage:.2f}%)"
        })

    return pd.DataFrame(results)

def procedure(df):
    procedure = df["Procedure"].astype("string").str.strip().str.lower()

    categories = [
        "lobectomy",
        "wedge",
        "segmentectomy",
        "pneumonectomy"
    ]

    # Assign all other valid procedures to "Other"
    procedure_group = procedure.where(
        procedure.isin(categories), "other"
    )

    # Preserve missing values
    procedure_group = procedure_group.mask(procedure.isna())

    total = procedure_group.notna().sum()

    results = []

    for category in categories + ["other"]:
        count = int((procedure_group == category).sum())
        percentage = (count / total * 100) if total else 0

        results.append({
            "Category": category.capitalize(),
            "Count": count,
            "Percentage": round(percentage, 2),
            "N (%)": f"{count} ({percentage:.2f}%)"
        })

    return pd.DataFrame(results)

def tumor_size(df):
    tumor_size = (
        df["Tumor size"]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(" ", "", regex=False)
    )

    categories = ["<3cm", "3-5cm", "5-7cm", ">7cm"]

    total = tumor_size.isin(categories).sum()

    results = []

    for category in categories:
        count = int((tumor_size == category).sum())
        percentage = (count / total * 100) if total else 0

        results.append({
            "Category": category,
            "Count": count,
            "Percentage": round(percentage, 2),
            "N (%)": f"{count} ({percentage:.2f}%)"
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    df_train     = pd.read_csv("Path to train split")
    df_val       = pd.read_csv("Path to validation split")
    df_test      = pd.read_csv("Path to test split")
    combined_df  = pd.concat([df_train, df_val, df_test], axis = 0, ignore_index = True)
    
    demo_summary = demographics(combined_df)
    pulm_summary = pulmonary_fn(df_test)
    func_summary = functional_status(df_test)
    proc_summary = procedure(df_test)
    tumo_summary = tumor_size(df_test)

    print(tumo_summary.to_string(index=False))