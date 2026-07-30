import json
import numpy as np
import pandas as pd
import os

# CatBoost pominięty: jego log zawiera pojedynczą konfigurację, więc nie ma
# czego sortować ani z czego wybierać.
FILES = {
    "XGBoost": "tuning-logs/tune_results_xgb_20260428.csv",
    "LightGBM": "tuning-logs/tune_results_lightgbm_20260428.csv",
    "FT-Transformer": "tuning-logs/tune_results_ft_transformer_20260428.csv"
}

LIMIT = 3

# Kryterium wyboru konfiguracji zgodne z oryginalną procedurą TableShift:
# Accuracy na zbiorze walidacyjnym ID, nie AUC i nie wynik na zbiorze testowym.
COL = 'validation_accuracy'


def extract_best_results():
    print("="*60)
    print(" NAJLEPSZE KONFIGURACJE HIPERPARAMETRÓW")
    print("="*60)
    
    for model_name, file_name in FILES.items():
        if not os.path.exists(file_name):
            print(f"\n[{model_name}] BŁĄD: Nie znaleziono pliku: {file_name}")
            continue
            
        df = pd.read_csv(file_name)
        which_col = COL
        if which_col not in df.columns:
            print(f"\n[{model_name}] Brak kolumny '{which_col}' w pliku: {file_name}")
            continue

        top_rows = df.sort_values(by=which_col, ascending=False).head(LIMIT)

        # Ray Tune zapisuje hiperparametry pod dwoma prefiksami, zależnie od tego,
        # czy model jest sklearn-owy, czy trenowany pętlą treningową PyTorch.
        param_cols = [col for col in df.columns if col.startswith('config/params/') or col.startswith('config/train_loop_config/')]
        
        print(f"\n--- {model_name.upper()} - TOP {LIMIT} ---")

        for rank, (_, row) in enumerate(top_rows.iterrows(), start=1):
            print(f"\n# {rank}: {which_col} = {row[which_col]:.6f}")
            print(f"  OOD Test AUC:      {row.get('ood_test-auc', float('nan'))}")
            print(f"  OOD Test Accuracy: {row.get('ood_test_accuracy', float('nan'))}")
            print(f"  ID Test AUC:       {row.get('id_test-auc', float('nan'))}")
            print(f"  ID Test Accuracy:  {row.get('id_test_accuracy', float('nan'))}")

            if param_cols:
                params = {}
                for col in param_cols:
                    clean_name = col.replace('config/params/', '').replace('config/train_loop_config/', '')
                    val = row[col]
                    if pd.notna(val):
                        params[clean_name] = val.item() if hasattr(val, 'item') else val

                print("  Hiperparametry:")
                print("    {")
                keys = list(params.keys())
                for i, key in enumerate(keys):
                    val = params[key]
                    if isinstance(val, str):
                        value_str = f'"{val}"'
                    elif isinstance(val, (bool,)):
                        value_str = str(val).lower()
                    elif isinstance(val, (int, np.integer)):
                        value_str = str(int(val))
                    elif isinstance(val, (float, np.floating)):
                        value_str = f"{val}"
                    else:
                        value_str = json.dumps(val)
                    comma = "," if i < len(keys) - 1 else ""
                    print(f'        "{key}": {value_str}{comma}')
                print("    }")
            else:
                print("  Brak hiperparametrów w tym pliku CSV.")

if __name__ == "__main__":
    extract_best_results()
