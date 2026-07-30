import pandas as pd
from tableshift import get_dataset
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, balanced_accuracy_score

DATASET_NAME = "diabetes_readmission"

# Rozszerzenie kroku 4: sprawdzamy, czy sygnał domenowy nie jest rozproszony
# po kilku cechach, przez co usunięcie samego admission_type_id byłoby za słabym testem.
DROP_SETS = {
    "full": [],
    "drop_admission_type_id": ["admission_type_id"],
    "drop_top4_domain_features": [
        "admission_type_id",
        "num_lab_procedures",
        "num_procedures",
        "medical_specialty_nan",
    ],
}

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_train, y_train, _, _ = dset.get_pandas("train")
X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

def fit_and_eval(Xtr, ytr, Xte, yte, split_name):
    """Trenuje sondę i zwraca komplet metryk na wskazanym zbiorze testowym.

    Konfiguracja identyczna jak w kroku 4, żeby wyniki obu ablacji dało się
    zestawić na jednym wykresie.
    """
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)[:, 1]
    preds = clf.predict(Xte)
    return {
        "split": split_name,
        "accuracy": accuracy_score(yte, preds),
        "roc_auc": roc_auc_score(yte, probs),
        "brier": brier_score_loss(yte, probs),
        "balanced_accuracy": balanced_accuracy_score(yte, preds),
    }

rows = []

for variant, drop_cols in DROP_SETS.items():
    Xtr = X_train.drop(columns=drop_cols, errors="ignore")
    Xid = X_id.drop(columns=drop_cols, errors="ignore")
    Xood = X_ood.drop(columns=drop_cols, errors="ignore")

    rows.append({"variant": variant, **fit_and_eval(Xtr, y_train, Xid, y_id, "id_test")})
    rows.append({"variant": variant, **fit_and_eval(Xtr, y_train, Xood, y_ood, "ood_test")})

results = pd.DataFrame(rows)
results.to_csv("leakage_step5_ablation_top4_domain_features.csv", index=False)

print(results)
print("\nZapisano: leakage_step5_ablation_top4_domain_features.csv")