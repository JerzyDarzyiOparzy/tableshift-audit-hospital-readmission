import pandas as pd
import numpy as np
from tableshift import get_dataset

DATASET_NAME = "diabetes_readmission"

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_train, y_train, _, _ = dset.get_pandas("train")
X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

# Profile liczymy na wszystkich splitach naraz, bo szukamy właściwości kolumny
# w całym zbiorze, a nie różnic między splitami.
X_all = pd.concat(
    [
        X_train.assign(__split__="train"),
        X_id.assign(__split__="id_test"),
        X_ood.assign(__split__="ood_test"),
    ],
    axis=0,
    ignore_index=True
)

def column_profile(df, col):
    """Statystyki opisowe jednej kolumny, nastawione na wykrywanie artefaktów.

    Kluczowe są dwa wskaźniki: unique_ratio bliskie 1 zdradza ukryty identyfikator
    rekordu, a top_ratio bliskie 1 kolumnę praktycznie stałą, która nie wnosi
    informacji, ale potrafi zaburzyć preprocessing.
    """
    s = df[col]
    n = len(s)
    n_missing = s.isna().sum()
    n_unique = s.nunique(dropna=False)
    top_freq = s.astype(str).fillna("<NA>").value_counts(dropna=False).iloc[0]
    top_ratio = top_freq / n
    unique_ratio = n_unique / n
    return {
        "column": col,
        "dtype": str(s.dtype),
        "n_unique": int(n_unique),
        "unique_ratio": float(unique_ratio),
        "n_missing": int(n_missing),
        "missing_ratio": float(n_missing / n),
        "top_freq": int(top_freq),
        "top_ratio": float(top_ratio),
    }

profiles = pd.DataFrame([column_profile(X_all, col) for col in X_all.columns if col != "__split__"])
profiles = profiles.sort_values(["unique_ratio", "n_unique"], ascending=[False, False]).reset_index(drop=True)

profiles.to_csv("leakage_step2_column_profiles.csv", index=False)
print("Zapisano: leakage_step2_column_profiles.csv")

print("\n=== TOP 20 kolumn o najwyższej unikalności ===")
print(profiles.head(20).to_string(index=False))

print("\n=== Kolumny prawie stałe (top_ratio >= 0.995) ===")
near_constant = profiles[profiles["top_ratio"] >= 0.995].copy()
print(near_constant.to_string(index=False))

print("\n=== Kolumny o wysokiej unikalności (unique_ratio >= 0.95) ===")
high_unique = profiles[profiles["unique_ratio"] >= 0.95].copy()
print(high_unique.to_string(index=False))

# Uzupełnienie analizy statystycznej: nazwa kolumny bywa jedyną wskazówką, że
# zmienna opisuje okoliczności rejestracji rekordu, a nie stan pacjenta.
suspicious_keywords = [
    "id", "patient", "encounter", "visit", "admission", "discharge",
    "record", "index", "hospital", "provider", "source", "date", "time"
]

def looks_suspicious(name):
    lname = name.lower()
    return any(k in lname for k in suspicious_keywords)

name_suspicious = profiles[profiles["column"].apply(looks_suspicious)].copy()

print("\n=== Kolumny podejrzane po nazwie ===")
print(name_suspicious.to_string(index=False))

name_suspicious.to_csv("leakage_step2_name_suspicious.csv", index=False)
high_unique.to_csv("leakage_step2_high_unique.csv", index=False)
near_constant.to_csv("leakage_step2_near_constant.csv", index=False)