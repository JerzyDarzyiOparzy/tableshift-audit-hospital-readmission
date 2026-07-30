import pandas as pd
import hashlib
from tableshift import get_dataset

DATASET_NAME = "diabetes_readmission"

print(f"Pobieranie danych dla: {DATASET_NAME}")
dset = get_dataset(DATASET_NAME)

X_train, y_train, _, _ = dset.get_pandas("train")
X_id, y_id, _, _ = dset.get_pandas("id_test")
X_ood, y_ood, _, _ = dset.get_pandas("ood_test")

print("Rozmiary splitów:")
print("train:", X_train.shape, y_train.shape)
print("id_test:", X_id.shape, y_id.shape)
print("ood_test:", X_ood.shape, y_ood.shape)

def canonicalize_df(X, y=None):
    """Sprowadza ramkę do postaci, w której identyczne rekordy dają identyczny hash.

    Kolumny są sortowane, a wartości rzutowane na tekst, żeby różnica w kolejności
    kolumn albo w typie (int vs float) nie ukryła faktycznego duplikatu.
    """
    Xc = X.copy()
    Xc = Xc.sort_index(axis=1)
    for col in Xc.columns:
        Xc[col] = Xc[col].astype(str).fillna("<NA>")
    if y is not None:
        yc = pd.Series(y).reset_index(drop=True).astype(str).fillna("<NA>")
        Xc = Xc.reset_index(drop=True)
        Xc["__target__"] = yc
    else:
        Xc = Xc.reset_index(drop=True)
    return Xc

def row_hashes(df):
    """Zwraca SHA-256 każdego wiersza. Separator || chroni przed sklejeniem
    sąsiednich pól w ten sam ciąg znaków."""
    hashes = []
    for row in df.itertuples(index=False, name=None):
        row_str = "||".join(map(str, row))
        h = hashlib.sha256(row_str.encode("utf-8")).hexdigest()
        hashes.append(h)
    return pd.Series(hashes)

def duplicate_report(name_a, hashes_a, name_b, hashes_b):
    set_a = set(hashes_a)
    set_b = set(hashes_b)
    inter = set_a & set_b
    print(f"\nPorównanie: {name_a} vs {name_b}")
    print(f"Liczba wspólnych hashy: {len(inter)}")
    print(f"% względem {name_a}: {100 * len(inter) / len(set_a):.6f}%")
    print(f"% względem {name_b}: {100 * len(inter) / len(set_b):.6f}%")
    return inter

# Wariant z etykietą wykrywa w pełni zduplikowane obserwacje.
train_full = canonicalize_df(X_train, y_train)
id_full = canonicalize_df(X_id, y_id)
ood_full = canonicalize_df(X_ood, y_ood)

train_full_h = row_hashes(train_full)
id_full_h = row_hashes(id_full)
ood_full_h = row_hashes(ood_full)

print("\n=== DUPLIKATY PEŁNYCH REKORDÓW (cechy + target) ===")
inter_train_id_full = duplicate_report("train", train_full_h, "id_test", id_full_h)
inter_train_ood_full = duplicate_report("train", train_full_h, "ood_test", ood_full_h)
inter_id_ood_full = duplicate_report("id_test", id_full_h, "ood_test", ood_full_h)

# Wariant bez etykiety łapie dodatkowo ten sam wektor cech opisany inną klasą,
# co też jest przeciekiem, choć nie duplikatem w ścisłym sensie.
train_x = canonicalize_df(X_train, y=None)
id_x = canonicalize_df(X_id, y=None)
ood_x = canonicalize_df(X_ood, y=None)

train_x_h = row_hashes(train_x)
id_x_h = row_hashes(id_x)
ood_x_h = row_hashes(ood_x)

print("\n=== DUPLIKATY CECH (bez targetu) ===")
inter_train_id_x = duplicate_report("train", train_x_h, "id_test", id_x_h)
inter_train_ood_x = duplicate_report("train", train_x_h, "ood_test", ood_x_h)
inter_id_ood_x = duplicate_report("id_test", id_x_h, "ood_test", ood_x_h)

summary = pd.DataFrame([
    ["train", "id_test", len(inter_train_id_full), len(inter_train_id_x)],
    ["train", "ood_test", len(inter_train_ood_full), len(inter_train_ood_x)],
    ["id_test", "ood_test", len(inter_id_ood_full), len(inter_id_ood_x)],
], columns=["split_a", "split_b", "duplicates_full_record", "duplicates_features_only"])

summary.to_csv("leakage_step1_duplicates_summary.csv", index=False)
print("\nZapisano: leakage_step1_duplicates_summary.csv")
print(summary)