import pandas as pd
import numpy as np
from tableshift import get_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer

DATASET_NAME = "diabetes_readmission"

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

# Etykietą nie jest tu readmisja, lecz przynależność domenowa:
# 0 = obserwacja z domeny ID, 1 = obserwacja z domeny OOD.
X_domain = pd.concat([X_id, X_ood], axis=0, ignore_index=True)
y_domain = np.concatenate([np.zeros(len(X_id)), np.ones(len(X_ood))])


def single_feature_domain_auc(X, y_dom, col):
    """AUC modelu jednocechowego predykującego przynależność do domeny ID/OOD."""
    x = X[[col]].copy()

    # zabezpieczenie na stringi / kategorie
    if not np.issubdtype(x[col].dtype, np.number):
        x[col] = x[col].astype("category").cat.codes

    imp = SimpleImputer(strategy="most_frequent")
    x_imp = imp.fit_transform(x)

    # jeśli kolumna jest stała, pomijamy
    if np.unique(x_imp).shape[0] < 2:
        return np.nan

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_imp, y_dom)
    probs = clf.predict_proba(x_imp)[:, 1]
    return roc_auc_score(y_dom, probs)


results = []
for col in X_domain.columns:
    try:
        auc = single_feature_domain_auc(X_domain, y_domain, col)
    except Exception:
        auc = np.nan
    results.append({"column": col, "domain_auc": auc})

res_df = pd.DataFrame(results)
res_df = res_df.sort_values("domain_auc", ascending=False).reset_index(drop=True)

res_df.to_csv("leakage_step3B_single_feature_domain_auc.csv", index=False)
print("Zapisano: leakage_step3B_single_feature_domain_auc.csv")

print("\n=== TOP 20 cech o najwyższym single-feature Domain AUC (ID vs OOD) ===")
print(res_df.head(20).to_string(index=False))
