import pandas as pd
from tableshift import get_dataset
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, balanced_accuracy_score

DATASET_NAME = "diabetes_readmission"

# Cecha o najwyższym Domain AUC z kroku 3B. Jeśli jej obecność zawyża wynik na
# OOD, usunięcie powinno ten wynik obniżyć.
DROP_COLS = ["admission_type_id"]

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_train, y_train, _, _ = dset.get_pandas("train")
X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

def fit_and_eval(Xtr, ytr, Xte, yte, split_name):
    """Trenuje sondę i zwraca komplet metryk na wskazanym zbiorze testowym.

    Hiperparametry są celowo domyślne, a nie te ze strojenia z Eksperymentu 1:
    porównujemy warianty zestawu cech, więc liczy się różnica między nimi,
    a nie maksymalny osiągalny wynik.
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

rows.append({"variant": "full", **fit_and_eval(X_train, y_train, X_id, y_id, "id_test")})
rows.append({"variant": "full", **fit_and_eval(X_train, y_train, X_ood, y_ood, "ood_test")})

X_train_drop = X_train.drop(columns=DROP_COLS, errors="ignore")
X_id_drop = X_id.drop(columns=DROP_COLS, errors="ignore")
X_ood_drop = X_ood.drop(columns=DROP_COLS, errors="ignore")

rows.append({"variant": "drop_admission_type_id", **fit_and_eval(X_train_drop, y_train, X_id_drop, y_id, "id_test")})
rows.append({"variant": "drop_admission_type_id", **fit_and_eval(X_train_drop, y_train, X_ood_drop, y_ood, "ood_test")})

results = pd.DataFrame(rows)
results.to_csv("leakage_step4_ablation_admission_type_id.csv", index=False)

print(results)
print("\nZapisano: leakage_step4_ablation_admission_type_id.csv")