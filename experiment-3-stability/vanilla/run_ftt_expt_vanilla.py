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

# Konfiguracja z Eksperymentu 1. Liczba epok i rozmiar batcha są niższe niż w
# przestrzeni referencyjnej TableShift, co wymusiła pojemność VRAM karty RTX A5000.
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
    "batch_size": 2048,  # referencyjnie 4096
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

    id_loader = dset.get_dataloader("id_test", batch_size=4096)
    ood_loader = dset.get_dataloader("ood_test", batch_size=4096)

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

    # Wyjście sieci bywa logitami zamiast prawdopodobieństw, a Brier Score
    # i próg decyzyjny wymagają wartości z przedziału [0, 1].
    if probs_id.min() < 0 or probs_id.max() > 1:
        probs_id = scipy.special.expit(probs_id)
        probs_ood = scipy.special.expit(probs_ood)

    # Domyślny próg 0.5 bez kalibracji, co jest jedyną różnicą względem wariantu post-hoc.
    preds_id = (probs_id >= 0.5).astype(int)
    preds_ood = (probs_ood >= 0.5).astype(int)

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
        f"[WYNIK] ft_transformer | "
        f"ID:  AUC={id_auc:.3f}, Acc={id_acc:.3f}, Bacc={id_bacc:.3f} | "
        f"OOD: AUC={ood_auc:.3f}, Acc={ood_acc:.3f}, Bacc={ood_bacc:.3f}"
    )

    record = pd.DataFrame([{
        "model": "ft_transformer",
        "dataset": args.experiment,
        "seed": args.seed,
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