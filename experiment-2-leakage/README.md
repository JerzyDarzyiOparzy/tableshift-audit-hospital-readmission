# Eksperyment 2: audyt leakage

Odpowiada rozdziałowi 9 pracy.

**Cel:** sprawdzić dane, cechy i preprocessing pod kątem trzech form przecieku informacji.
Eksperyment jest analityczny, bo przedmiotem weryfikacji są dane, a nie zachowanie wytrenowanych
klasyfikatorów.

| Forma leakage | Definicja | Wynik |
|---|---|---|
| **split leakage** | ta sama obserwacja w więcej niż jednym splicie | nie wykryto |
| **target leakage** | cecha niosąca informację o etykiecie niedostępną w chwili predykcji | nie wykryto |
| **domain leakage** | cecha pozwalająca rozpoznać domenę ID/OOD przez artefakt, nie przez treść | wykryto sygnał, wpływ praktyczny pomijalny |

## Pliki

| Skrypt | Co robi | Wynik |
|---|---|---|
| `01_split_leakage_duplicates.py` | hashe SHA-256 rekordów, porównanie wszystkich par splitów (z etykietą i bez) | `leakage_step1_duplicates_summary.csv` |
| `02_column_profiles.py` | profile kolumn: unikalność, braki, cechy prawie stałe, heurystyka po nazwach | `leakage_step2_*.csv` |
| `03a_target_auc.py` | Target AUC, czyli model jednocechowy predykujący readmisję | `leakage_step3A_single_feature_target_auc.csv` |
| `03b_domain_auc.py` | Domain AUC, czyli model jednocechowy predykujący przynależność ID vs OOD | `leakage_step3B_single_feature_domain_auc.csv` |
| `04_ablation_admission_type_id.py` | ablacja: XGBoost bez `admission_type_id` | `leakage_step4_ablation_admission_type_id.csv` |
| `05_ablation_top4_domain_features.py` | ablacja: XGBoost bez top-4 cech domenowych | `leakage_step5_ablation_top4_domain_features.csv` |
| `06_wykresy_leakage.py` | Rysunki 2, 3 i 4 z pracy | `target_auc_top10.png`, `domain_auc_top10.png`, `ablation_roc_auc.png` |

Wyniki znajdują się w katalogu [`output/`](output/).

## Kluczowa obserwacja

`admission_type_id` osiąga **Domain AUC = 0.880**, przy 0.651 dla kolejnej cechy w rankingu.
Zmienna odróżnia domenę ID od OOD skuteczniej, niż uzasadnia to jej zawartość kliniczna. To profil
typowy dla artefaktu domenowego (*shortcut learning*).

Analiza ablacyjna pokazuje jednak, że usunięcie tej cechy nie zmienia ROC AUC na OOD Test
(0.685 → 0.685). Sygnał jest wykrywalny analitycznie, ale nie zawyża mierzalnie wyniku, a obserwowany
shift gap pozostaje zjawiskiem realnym, nie artefaktem kilku zmiennych.

## Uruchomienie

Skrypty uruchamiać w kolejności numerycznej; każdy pobiera dane przez API TableShift i zapisuje CSV
do bieżącego katalogu roboczego.

```bash
python 01_split_leakage_duplicates.py
python 02_column_profiles.py
python 03a_target_auc.py
python 03b_domain_auc.py
python 04_ablation_admission_type_id.py
python 05_ablation_top4_domain_features.py
python 06_wykresy_leakage.py
```

`06_wykresy_leakage.py` oczekuje plików CSV z kroków 3A, 3B i 5 w bieżącym katalogu.
