#!/bin/bash

DATASET="diabetes_readmission"

CSV_GBDT="results_stability_gbdt_post-hoc.csv"
CSV_FTT="results_stability_ftt_post-hoc.csv"

echo "==========================================================="
echo "Rozpoczynam równoległy audyt TableShift dla: $DATASET"
echo "==========================================================="

# 300 przebiegów na CPU: trzy modele GBDT po 100 seedów każdy.
run_gbdt() {
    MODELS=("xgb" "lightgbm" "catboost")
    for MODEL in "${MODELS[@]}"; do
        echo "[GBDT Job] Rozpoczynam model: $MODEL"
        for SEED in {1..100}; do
            python run_gbdt_expt_post-hoc.py \
                --experiment "$DATASET" \
                --model "$MODEL" \
                --seed "$SEED" \
                --out_csv "$CSV_GBDT"
        done
        echo "[GBDT Job] Zakończono 100 seedów dla $MODEL"
    done
    echo ">> ZAKOŃCZONO AUDYT GBDT <<"
}

run_ftt() {
    echo "[FTT Job] Rozpoczynam model: ft_transformer"
    for SEED in {1..20}; do
        python run_ftt_expt_post-hoc.py \
            --experiment "$DATASET" \
            --seed "$SEED" \
            --out_csv "$CSV_FTT"
    done
    echo ">> ZAKOŃCZONO AUDYT FT-TRANSFORMER <<"
}

# GBDT liczy się na CPU, FT-Transformer na GPU, więc oba strumienie mogą
# działać równolegle bez rywalizacji o ten sam zasób.
run_gbdt &
PID_GBDT=$!

run_ftt &
PID_FTT=$!

echo "Uruchomiono procesy w tle!"
echo "PID GBDT: $PID_GBDT"
echo "PID FT-Transformer: $PID_FTT"
echo "Logi zapisywane są bezpośrednio na dysk do plików: $CSV_GBDT oraz $CSV_FTT"

wait $PID_GBDT
wait $PID_FTT

echo "==========================================================="
echo "CAŁKOWITY AUDYT (GBDT + FTT) ZAKOŃCZONY POMYŚLNIE!"
echo "Pliki CSV są gotowe do analizy do pracy magisterskiej."
echo "==========================================================="