import pandas as pd
import numpy as np
from tableshift import get_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer

DATASET_NAME = "diabetes_readmission"

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_train, y_train, _, _ = dset.get_pandas("train")
X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

def single_feature_auc(X_tr, y_tr, X_te, y_te, col):
    """AUC modelu zbudowanego na jednej cesze, czyli siła jej związku z etykietą.

    Wartość bliska 1 oznaczałaby, że pojedyncza zmienna niemal rozstrzyga o
    readmisji, co jest typowym objawem target leakage.
    """
    xtr = X_tr[[col]].copy()
    xte = X_te[[col]].copy()

    for df in [xtr, xte]:
        if not np.issubdtype(df[col].dtype, np.number):
            df[col] = df[col].astype("category").cat.codes

    imp = SimpleImputer(strategy="most_frequent")
    xtr_imp = imp.fit_transform(xtr)
    xte_imp = imp.transform(xte)

    # Cecha stała nie niesie sygnału, a regresja logistyczna nie ma czego dopasować.
    if np.unique(xtr_imp).shape[0] < 2:
        return np.nan

    clf = LogisticRegression(max_iter=1000)
    clf.fit(xtr_imp, y_tr)
    probs = clf.predict_proba(xte_imp)[:, 1]
    return roc_auc_score(y_te, probs)

results = []
for col in X_train.columns:
    try:
        auc_id = single_feature_auc(X_train, y_train, X_id, y_id, col)
        auc_ood = single_feature_auc(X_train, y_train, X_ood, y_ood, col)
        results.append({"column": col, "auc_id": auc_id, "auc_ood": auc_ood})
    except Exception:
        results.append({"column": col, "auc_id": np.nan, "auc_ood": np.nan})

# Ranking po maksimum z obu splitów: cecha podejrzana choćby na jednym z nich
# powinna trafić na górę listy.
res_df = pd.DataFrame(results)
res_df["max_auc"] = res_df[["auc_id", "auc_ood"]].max(axis=1)
res_df = res_df.sort_values("max_auc", ascending=False).reset_index(drop=True)

res_df.to_csv("leakage_step3A_single_feature_target_auc.csv", index=False)
print("Zapisano: leakage_step3A_single_feature_target_auc.csv")

print("\n=== TOP 20 cech o najwyższym single-feature AUC względem targetu ===")
print(res_df.head(20).to_string(index=False))