# Eksperyment 3: stabilność rankingów i kalibracja

Odpowiada rozdziałowi 10 pracy.

**Cel:** sprawdzić, czy ranking modeli jest odporny na trzy źródła zmienności proceduralnej:
losowość procesu uczenia (seed), wybór metryki ewaluacyjnej i wybór progu decyzyjnego.

**Protokół:** każdy model trenowany wielokrotnie przy niezmiennych hiperparametrach i zmiennym
seedzie, czyli **100 uruchomień** dla modeli GBDT i **19** dla FT-Transformera (ograniczenie budżetu
obliczeniowego; pojedynczy przebieg FTT trwa ponad godzinę na RTX A5000). Zamiast pojedynczego
punktu pomiarowego otrzymujemy pełny rozkład wyników.

## Dwa warianty

| Katalog | Wariant | Próg decyzyjny |
|---|---|---|
| [`vanilla/`](vanilla/) | bez kalibracji | domyślny 0.5 |
| [`posthoc/`](posthoc/) | z kalibracją post hoc | wyznaczony na **ID val** przez maksymalizację Balanced Accuracy (siatka 99 progów z [0.01, 0.99]) |

Oba warianty używają identycznych hiperparametrów i identycznych seedów, więc różnią się wyłącznie
sposobem binaryzacji predykcji. ROC AUC i Brier Score są liczone na surowych prawdopodobieństwach,
więc nie zmieniają się między wariantami. To celowa własność kontrolna eksperymentu.

## Wyniki

### Rozkłady OOD ROC AUC

| Model | n | OOD ROC AUC (mean ± std) | ID ROC AUC (mean ± std) |
|---|---|---|---|
| XGBoost | 100 | 0.6504 ± 0.0006 | 0.6616 ± 0.0007 |
| LightGBM | 100 | 0.6636 ± 0.0020 | 0.6923 ± 0.0037 |
| CatBoost | 100 | **0.6806 ± 0.0002** | 0.7009 ± 0.0004 |
| FT-Transformer | 19 | 0.6789 ± 0.0037 | 0.6966 ± 0.0023 |

CatBoost jest jednocześnie najlepszy i najbardziej powtarzalny. FT-Transformer osiąga porównywalną
medianę przy największym rozrzucie, a przy n=19 wnioski o kształcie jego rozkładu są orientacyjne.

### Efekt kalibracji progu (OOD Balanced Accuracy)

| Model | próg 0.5 | po kalibracji | Δ |
|---|---|---|---|
| XGBoost | 0.5101 | 0.6112 | **+0.1011** |
| LightGBM | 0.6122 | 0.6138 | +0.0016 |
| CatBoost | 0.6186 | 0.6272 | +0.0086 |
| FT-Transformer | 0.6210 | 0.6246 | +0.0036 |

Bez kalibracji XGBoost wygląda na model o skuteczności bliskiej losowej, mimo ROC AUC = 0.650.
Regularyzacja L1/L2 koncentruje jego predykcje poniżej 0.5, więc domyślny próg klasyfikuje zbyt wiele
obserwacji jako klasę negatywną. Efekt kalibracji jest tu **diagnostyką architektury**, a nie korektą
błędu w danych: CatBoost, produkujący natywnie dobrze skalibrowane prawdopodobieństwa dzięki
strukturze *oblivious trees*, wymaga kalibracji w najmniejszym stopniu.

## Struktura plików

```
vanilla/
├── run_gbdt_expt_vanilla.py      # jeden przebieg GBDT: --model, --seed, --out_csv
├── run_ftt_expt_vanilla.py       # jeden przebieg FT-Transformera: --seed, --out_csv
├── run_all_vanilla.sh            # orkiestracja: 100 seedów x 3 modele GBDT || 20 seedów FTT
├── mean_all_metrics.py           # agregacja mean ± std, rankingi OOD, heatmapa
├── mean_all_metrics_wykres.py    # barplot ID vs OOD dla 4 metryk (czyta output/aggregated_metrics.csv)
├── wykresy_stabilnosc.py         # ECDF, boxplot, wpływ agregacji, generalization gap
├── results_stability_gbdt_vanilla.csv   # 300 wierszy (3 modele x 100 seedów)
├── results_stability_ftt_vanilla.csv    # 19 wierszy
└── wykresy/

posthoc/
├── run_gbdt_expt_post-hoc.py     # jak wyżej, dodatkowo kalibracja progu na ID val
├── run_ftt_expt_post-hoc.py
├── run_all_post-hoc.sh
├── rozrzut_progu_decyzyjnego.py  # statystyki optymalnych progów per model (Tabela 7)
├── wykresy_stabilnosc_posthoc.py
├── results_stability_*_post-hoc.csv     # dodatkowa kolumna: best_thresh
└── wykresy/
```

Każdy przebieg dopisuje jeden wiersz do wspólnego CSV (`mode="a"`), więc przerwany eksperyment można
wznowić bez utraty dotychczasowych wyników.

## Uruchomienie

```bash
cd vanilla
bash run_all_vanilla.sh          # UWAGA: pełny przebieg to wiele godzin obliczeń
python mean_all_metrics.py
python mean_all_metrics_wykres.py
python wykresy_stabilnosc.py

cd ../posthoc
bash run_all_post-hoc.sh
python rozrzut_progu_decyzyjnego.py
python wykresy_stabilnosc_posthoc.py
```

Skrypty analityczne działają na zakomitowanych plikach CSV, więc można je uruchomić bez powtarzania
treningu.
