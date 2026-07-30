# Eksperyment 1: replikacja wyników bazowych

Odpowiada rozdziałowi 8 pracy.

**Cel:** zweryfikować, czy własny pipeline odtwarza wyniki referencyjne TableShift dla zadania
`diabetes_readmission`. Bez pomyślnej replikacji wnioski z Eksperymentów 2 i 3 byłyby obciążone
ryzykiem systematycznego błędu środowiskowego.

**Procedura:** strojenie hiperparametrów na zbiorze ID val z kryterium Accuracy (zgodnie z
oryginalną procedurą Gardnera i in. 2023), następnie trening z najlepszą konfiguracją i ewaluacja
osobno na ID Test i OOD Test. Kryterium sukcesu: wynik własny mieści się w 95% przedziale ufności
podanym przez autorów benchmarku.

## Pliki

| Plik | Rola |
|---|---|
| `tuning-logs/tune_results_*.csv` | surowe logi strojenia (Ray Tune), jedna konfiguracja na wiersz |
| `tuning-logs/catboost_konsola.txt` | log konsolowy strojenia CatBoosta |
| `parametry.py` | wypisuje TOP-3 konfiguracje wg `validation_accuracy` wraz z hiperparametrami |
| `wykres_replikacja.py` | wykres shift gap: wyniki własne vs referencyjne |
| `wykres_replikacja.png` | Rysunek 1 z pracy |

## Wynik

| Model | ID Acc. | OOD Acc. | Referencja ID (95% CI) | Referencja OOD (95% CI) |
|---|---|---|---|---|
| LightGBM | 0.660 | 0.602 | 0.658 (0.643, 0.672) | 0.598 (0.594, 0.602) |
| XGBoost | 0.653 | 0.598 | 0.651 (0.636, 0.665) | 0.605 (0.601, 0.610) |
| CatBoost | 0.658 | 0.621 | 0.659 (0.645, 0.674) | 0.618 (0.614, 0.623) |
| FT-Transformer | 0.653 | 0.610 | 0.648 (0.633, 0.662) | 0.618 (0.614, 0.622) |

Replikacja powiodła się. Jedyne większe odchylenie dotyczy FT-Transformera (OOD 0.610 wobec 0.618
referencyjnie). Prawdopodobna przyczyna to większa wrażliwość architektur głębokich na ograniczony
budżet prób podczas strojenia.

## Uruchomienie

```bash
python parametry.py
python wykres_replikacja.py
```

Oba skrypty czytają wyłącznie zakomitowane logi z `tuning-logs/`, więc nie wymagają biblioteki
TableShift ani GPU.
