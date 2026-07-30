import os
import argparse
import random
import numpy as np
import pandas as pd
import scipy.special
import torch

# TableShift odwołuje się do collections.Mapping, usuniętego w Pythonie 3.10.
import collections
import collections.abc
collections.Mapping = collections.abc.Mapping

from tableshift.core import get_dataset
from tableshift.models.default_hparams import get_default_config
from tableshift.models.utils import get_estimator
from tableshift.models.training import train
from tableshift.models.torchutils import get_predictions_and_labels
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    balanced_accuracy_score,
    brier_score_loss,
)

# Konfiguracja z Eksperymentu 1. Liczba epok jest niższa niż w przestrzeni
# referencyjnej TableShift, co wymusiła pojemność VRAM karty RTX A5000.
BEST_PARAMS = {
    "attention_dropout": 0.4377779389226504,
    "d_token": 512,
    "dropouts": 0.3096077391984128,
    "ffn_dropout": 0.147175222624847,
    "ffn_factor": 1.0849524040524403,
    "lr": 0.0009143235056656,
    "n_blocks": 3,
    "n_epochs": 15,  # referencyjnie 65
    "num_layers": 1,
    "residual_dropout": 0.0516033745299278,
    "weight_decay": 1.0288088036756564e-06,
    "batch_size": 4096,
}


def seed_everything(seed=42):
    """Ustawia wszystkie źródła losowości, jakie wpływają na trening w PyTorch.

    Sam torch.manual_seed nie wystarcza: inicjalizacja wag, kolejność mini-batchy
    i dropout korzystają z różnych generatorów, a cuDNN domyślnie wybiera
    niedeterministyczne algorytmy splotu.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        help="Nazwa datasetu")
    parser.add_argument("--seed", type=int, required=True,
                        help="Ziarno losowości")
    parser.add_argument("--out_csv", type=str, required=True,
                        help="Zrzut wyników do CSV")
    args = parser.parse_args()

    seed_everything(args.seed)

    dset = get_dataset(args.experiment)
    config = get_default_config("ft_transformer", dset)
    config.update(BEST_PARAMS)

    estimator = get_estimator("ft_transformer", **config)
    estimator = train(estimator, dset, config=config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.to(device)
    estimator.eval()

    val_loader = dset.get_dataloader("validation", batch_size=4096)
    id_loader = dset.get_dataloader("id_test", batch_size=4096)
    ood_loader = dset.get_dataloader("ood_test", batch_size=4096)

    probs_val, y_val = get_predictions_and_labels(
        estimator, val_loader, device=device, as_logits=False
    )
    if isinstance(probs_val, torch.Tensor):
        probs_val = probs_val.detach().cpu().numpy()
    if isinstance(y_val, torch.Tensor):
        y_val = y_val.detach().cpu().numpy()

    probs_val = probs_val.squeeze()
    y_val = y_val.squeeze()

    # Wyjście sieci bywa logitami zamiast prawdopodobieństw, a próg decyzyjny
    # wymaga wartości z przedziału [0, 1].
    if probs_val.min() < 0 or probs_val.max() > 1:
        probs_val = scipy.special.expit(probs_val)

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

    print(
        f"[KALIBRACJA] Najlepszy próg (validation, Bacc): "
        f"{best_thresh:.4f}, Bacc_val={best_bacc:.4f}"
    )

    probs_id, y_id = get_predictions_and_labels(
        estimator, id_loader, device=device, as_logits=False
    )
    probs_ood, y_ood = get_predictions_and_labels(
        estimator, ood_loader, device=device, as_logits=False
    )

    if isinstance(probs_id, torch.Tensor):
        probs_id = probs_id.detach().cpu().numpy()
    if isinstance(y_id, torch.Tensor):
        y_id = y_id.detach().cpu().numpy()
    if isinstance(probs_ood, torch.Tensor):
        probs_ood = probs_ood.detach().cpu().numpy()
    if isinstance(y_ood, torch.Tensor):
        y_ood = y_ood.detach().cpu().numpy()

    probs_id = probs_id.squeeze()
    y_id = y_id.squeeze()
    probs_ood = probs_ood.squeeze()
    y_ood = y_ood.squeeze()

    if probs_id.min() < 0 or probs_id.max() > 1:
        probs_id = scipy.special.expit(probs_id)
        probs_ood = scipy.special.expit(probs_ood)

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
        f"[WYNIK] ft_transformer (post-hoc) | "
        f"ID:  AUC={id_auc:.3f}, Acc={id_acc:.3f}, Bacc={id_bacc:.3f} | "
        f"OOD: AUC={ood_auc:.3f}, Acc={ood_acc:.3f}, Bacc={ood_bacc:.3f}"
    )

    # best_thresh trafia do CSV, bo rozrzut progów między seedami jest osobnym
    # wynikiem analizowanym w rozrzut_progu_decyzyjnego.py.
    record = pd.DataFrame([{
        "model": "ft_transformer",
        "dataset": args.experiment,
        "seed": args.seed,
        "best_thresh": best_thresh,
        "id_auc": id_auc, "ood_auc": ood_auc,
        "id_acc": id_acc, "ood_acc": ood_acc,
        "id_bacc": id_bacc, "ood_bacc": ood_bacc,
        "id_brier": id_brier, "ood_brier": ood_brier,
    }])

    record.to_csv(
        args.out_csv,
        mode="a",
        header=not os.path.exists(args.out_csv),
        index=False,
    )


if __name__ == "__main__":
    main()