import os
import argparse
import pandas as pd
import numpy as np

# TableShift odwołuje się do collections.Mapping, usuniętego w Pythonie 3.10.
import collections
import collections.abc
collections.Mapping = collections.abc.Mapping

from tableshift.core import get_dataset
from tableshift.models.utils import get_estimator
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    balanced_accuracy_score,
    brier_score_loss,
)

# Te same konfiguracje co w wariancie vanilla, żeby oba warianty różniły się
# wyłącznie sposobem wyznaczania progu decyzyjnego.
BEST_PARAMS = {
    "xgb": {
        "alpha": 0.1908414627567851,
        "colsample_bylevel": 0.8589632828256617,
        "colsample_bytree": 0.9194052928232626,
        "gamma": 7.211521047759953e-06,
        "lambda": 0.0001777639216982,
        "learning_rate": 0.0027837095800089,
        "max_bin": 128,
        "max_depth": 4,
        "min_child_weight": 77.55504958777621,
        "subsample": 0.5752945056301493
    },
    "lightgbm": {
        "colsample_bylevel": 0.9052993821741177,
        "colsample_bytree": 0.7956327235874847,
        "learning_rate": 0.3800515631350271,
        "max_depth": 10,
        "min_child_samples": 16,
        "min_child_weight": 2.9018655692250227e-05,
        "reg_alpha": 1.9667251574349853e-05,
        "reg_lambda": 1.221975493899088,
        "subsample": 0.8894885549165509
    },
    "catboost": {
        "learning_rate": 0.004436,
        "depth": 9,
        "bagging_temperature": 0.000094,
        "l2_leaf_reg": 1,
        "leaf_estimation_iterations": 5,
        "bootstrap_type": "Bayesian"
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        help="Nazwa datasetu")
    parser.add_argument("--model", type=str, required=True,
                        choices=["xgb", "lightgbm", "catboost"])
    parser.add_argument("--seed", type=int, required=True,
                        help="Ziarno losowości")
    parser.add_argument("--out_csv", type=str, required=True,
                        help="Ścieżka do pliku wynikowego CSV")
    args = parser.parse_args()

    dset = get_dataset(args.experiment)

    # Podział ról: train do uczenia, validation (ID) wyłącznie do kalibracji progu,
    # oba zbiory testowe tylko do końcowej ewaluacji.
    X_tr, y_tr, _, _ = dset.get_pandas("train")
    X_val, y_val, _, _ = dset.get_pandas("validation")
    X_id,  y_id,  _, _ = dset.get_pandas("id_test")
    X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

    params = BEST_PARAMS[args.model].copy()

    if args.model in ["xgb", "lightgbm"]:
        if args.model == "xgb":
            params["random_state"] = args.seed
            params["eval_metric"] = "logloss"
        else:  # lightgbm
            params["random_state"] = args.seed
            params["deterministic"] = True
            params["verbose"] = -1

        clf = get_estimator(args.model, **params)
        clf.fit(X_tr, y_tr)

        probs_val = clf.predict_proba(X_val)[:, 1]
        probs_id = clf.predict_proba(X_id)[:, 1]
        probs_ood = clf.predict_proba(X_ood)[:, 1]

    elif args.model == "catboost":
        from catboost import CatBoostClassifier

        params["random_seed"] = args.seed
        params["verbose"] = False

        cat_features = dset.cat_idxs
        cat_cols = X_tr.columns[cat_features]

        # CatBoost obsługuje zmienne kategoryczne natywnie, ale wymaga ich
        # jako stringów bez braków danych.
        X_tr_cb = X_tr.copy()
        X_val_cb = X_val.copy()
        X_id_cb = X_id.copy()
        X_ood_cb = X_ood.copy()

        for col in cat_cols:
            X_tr_cb[col]  = X_tr_cb[col].astype(str).fillna("missing")
            X_val_cb[col] = X_val_cb[col].astype(str).fillna("missing")
            X_id_cb[col]  = X_id_cb[col].astype(str).fillna("missing")
            X_ood_cb[col] = X_ood_cb[col].astype(str).fillna("missing")

        clf = CatBoostClassifier(**params)
        clf.fit(X_tr_cb, y_tr, cat_features=cat_features)

        probs_val = clf.predict_proba(X_val_cb)[:, 1]
        probs_id = clf.predict_proba(X_id_cb)[:, 1]
        probs_ood = clf.predict_proba(X_ood_cb)[:, 1]

    # Próg wybierany na zbiorze walidacyjnym ID, nigdy na testowym: inaczej
    # kalibracja podglądałaby zbiór, na którym model jest potem oceniany.
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thresh = 0.5
    best_bacc = 0.0

    for t in thresholds:
        preds_val = (probs_val >= t).astype(int)
        bacc = balanced_accuracy_score(y_val, preds_val)
        if bacc > best_bacc:
            best_bacc = bacc
            best_thresh = t

    print(f"[KALIBRACJA] Najlepszy próg (validation, Bacc): "
          f"{best_thresh:.4f}, Bacc_val={best_bacc:.4f}")

    # ROC AUC i Brier liczone są na surowych prawdopodobieństwach, więc próg
    # wpływa wyłącznie na Accuracy i Balanced Accuracy.
    preds_id = (probs_id >= best_thresh).astype(int)
    preds_ood = (probs_ood >= best_thresh).astype(int)

    # ID
    id_auc = roc_auc_score(y_id, probs_id)
    id_acc = accuracy_score(y_id, preds_id)
    id_bacc = balanced_accuracy_score(y_id, preds_id)
    id_brier = brier_score_loss(y_id, probs_id)

    # OOD
    ood_auc = roc_auc_score(y_ood, probs_ood)
    ood_acc = accuracy_score(y_ood, preds_ood)
    ood_bacc = balanced_accuracy_score(y_ood, preds_ood)
    ood_brier = brier_score_loss(y_ood, probs_ood)

    print(
        f"[WYNIK] {args.model} | "
        f"ID:  AUC={id_auc:.3f}, Bacc={id_bacc:.3f}, Acc={id_acc:.3f} | "
        f"OOD: AUC={ood_auc:.3f}, Bacc={ood_bacc:.3f}, Acc={ood_acc:.3f}"
    )

    # best_thresh trafia do CSV, bo rozrzut progów między seedami jest osobnym
    # wynikiem analizowanym w rozrzut_progu_decyzyjnego.py.
    record = pd.DataFrame([{
        "model": args.model,
        "dataset": args.experiment,
        "seed": args.seed,
        "best_thresh": best_thresh,
        "id_auc": id_auc, "ood_auc": ood_auc,
        "id_acc": id_acc, "ood_acc": ood_acc,
        "id_bacc": id_bacc, "ood_bacc": ood_bacc,
        "id_brier": id_brier, "ood_brier": ood_brier,
    }])

    # Dopisywanie pojedynczego wiersza pozwala wznowić przerwaną serię seedów
    # bez utraty dotychczasowych wyników.
    record.to_csv(
        args.out_csv,
        mode="a",
        header=not os.path.exists(args.out_csv),
        index=False,
    )


if __name__ == "__main__":
    main()