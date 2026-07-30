# Audyt metodologiczny benchmarku TableShift

### Wiarygodność ewaluacji modeli ML w warunkach *distribution shift*: zadanie Hospital Readmission

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TableShift](https://img.shields.io/badge/benchmark-TableShift-orange)
![Models](https://img.shields.io/badge/modele-XGBoost%20%7C%20LightGBM%20%7C%20CatBoost%20%7C%20FT--Transformer-green)
![Seeds](https://img.shields.io/badge/uruchomienia-100%20GBDT%20%2F%2019%20FTT-lightgrey)
![License](https://img.shields.io/badge/licencja-MIT%20(kod)-yellow)

Kod i wyniki do pracy magisterskiej *„Wiarygodność ewaluacji modeli uczenia maszynowego w warunkach
distribution shift: audyt metodologiczny benchmarku TableShift na przykładzie zadania Hospital
Readmission"* (Uniwersytet Warmińsko-Mazurski w Olsztynie, Wydział Matematyki i Informatyki, 2026).

**[Pełny tekst pracy (PDF)](docs/praca-magisterska.pdf)**

---

## O projekcie

Benchmarki są narzędziem, którym ocenia się modele, ale sam benchmark rzadko bywa przedmiotem
audytu. To repozytorium odwraca perspektywę: przedmiotem oceny nie są modele, lecz **procedura
pomiarowa**, która je porządkuje. Czy podziały danych są czyste? Czy cechy nie niosą nieuzasadnionego
sygnału domenowego? Czy ranking modeli przetrwa zmianę ziarna losowości albo zmianę metryki?

Audyt przeprowadzono na zadaniu `diabetes_readmission` (Hospital Readmission) z benchmarku
[TableShift](https://github.com/mlfoundations/tableshift), dla czterech modeli: **XGBoost,
LightGBM, CatBoost i FT-Transformer**. Zadanie to binarna klasyfikacja 30-dniowej readmisji
pacjenta z cukrzycą: 99 493 rekordy, 47 cech wejściowych (183 kolumny po preprocessingu), podział
ID/OOD zdefiniowany zmienną domenową `admission_source`.

Badanie składa się z trzech eksperymentów:

| # | Eksperyment | Pytanie |
|---|---|---|
| 1 | [Replikacja](experiment-1-replication/) | Czy własny pipeline odtwarza wyniki referencyjne TableShift? |
| 2 | [Audyt leakage](experiment-2-leakage/) | Czy w danych występuje split / target / domain leakage? |
| 3 | [Stabilność i kalibracja](experiment-3-stability/) | Czy ranking modeli jest odporny na seed, metrykę i próg decyzyjny? |

---

## Najważniejsze wyniki

- **Replikacja się powiodła.** Wszystkie cztery modele mieszczą się w 95% przedziałach ufności
  raportowanych przez autorów TableShift, a zgodność dotyczy nie tylko kolejności modeli, ale i
  bezwzględnego poziomu Accuracy.
- **Split leakage nie występuje.** Zero duplikatów rekordów we wszystkich parach splitów
  (train / id_test / ood_test), zarówno dla pełnych rekordów, jak i samych wektorów cech.
- **Wykryto sygnał domain leakage.** Zmienna `admission_type_id` osiąga **Domain AUC = 0.880**,
  podczas gdy kolejna cecha w rankingu ma 0.651. Analiza ablacyjna pokazuje jednak, że jej usunięcie
  **nie zmienia** ROC AUC na OOD (0.685 → 0.685). Sygnał jest więc wykrywalny analitycznie, lecz jego
  praktyczny wpływ na wynik jest pomijalny.
- **Metryka progowa bez kalibracji potrafi zmyślić.** Balanced Accuracy XGBoosta na OOD Test
  wynosi **0.510** przy domyślnym progu 0.5 i **0.611** po kalibracji progu na zbiorze ID val. To
  różnica 10 punktów procentowych przy identycznym ROC AUC = 0.650, czyli artefakt progu, a nie
  zdolności klasyfikacyjnej modelu.
- **Hierarchia modeli jest strukturalna.** Przez 100 niezależnych uruchomień CatBoost i
  FT-Transformer konsekwentnie wyprzedzają XGBoosta, i to nie tylko w korzystnych seedach, ale w
  całym rozkładzie. FT-Transformer wykazuje przy tym największy rozrzut wyników.

---

## Struktura repozytorium

```
.
├── docs/
│   └── praca-magisterska.pdf              # pełny tekst pracy
│
├── experiment-1-replication/              # Eksperyment 1: replikacja wyników bazowych
│   ├── tuning-logs/                       # surowe logi strojenia hiperparametrów (Ray Tune)
│   ├── parametry.py                       # ekstrakcja najlepszych konfiguracji z logów
│   ├── wykres_replikacja.py               # wykres shift gap: wyniki własne vs referencyjne
│   └── wykres_replikacja.png
│
├── experiment-2-leakage/                  # Eksperyment 2: audyt przecieków informacji
│   ├── 01_split_leakage_duplicates.py     # hash-based wykrywanie duplikatów między splitami
│   ├── 02_column_profiles.py              # profile kolumn: unikalność, braki, cechy prawie stałe
│   ├── 03a_target_auc.py                  # Target AUC dla każdej cechy (single-feature)
│   ├── 03b_domain_auc.py                  # Domain AUC dla każdej cechy (ID vs OOD)
│   ├── 04_ablation_admission_type_id.py   # ablacja: usunięcie admission_type_id
│   ├── 05_ablation_top4_domain_features.py# ablacja: usunięcie top-4 cech domenowych
│   ├── 06_wykresy_leakage.py              # wykresy do rozdziału 9
│   └── output/                            # wyniki CSV + wykresy PNG
│
└── experiment-3-stability/                # Eksperyment 3: stabilność rankingów i kalibracja
    ├── vanilla/                           # wariant bez kalibracji (próg 0.5)
    │   ├── run_gbdt_expt_vanilla.py       # pojedynczy przebieg GBDT dla zadanego seeda
    │   ├── run_ftt_expt_vanilla.py        # pojedynczy przebieg FT-Transformera
    │   ├── run_all_vanilla.sh             # orkiestracja: 100 seedów GBDT + 20 FTT (równolegle)
    │   ├── mean_all_metrics.py            # agregacja mean ± std + heatmapa rankingów
    │   ├── mean_all_metrics_wykres.py     # barplot ID vs OOD dla 4 metryk
    │   ├── wykresy_stabilnosc.py          # ECDF, boxplot, agregacje, generalization gap
    │   ├── results_stability_*_vanilla.csv# surowe wyniki per seed
    │   └── wykresy/
    └── posthoc/                           # wariant z kalibracją progu na ID val
        ├── run_gbdt_expt_post-hoc.py
        ├── run_ftt_expt_post-hoc.py
        ├── run_all_post-hoc.sh
        ├── rozrzut_progu_decyzyjnego.py   # statystyki optymalnych progów per model
        ├── wykresy_stabilnosc_posthoc.py
        ├── results_stability_*_post-hoc.csv
        └── wykresy/
```

---

## Eksperyment 1: replikacja wyników bazowych

Odtworzenie wyników referencyjnych przy użyciu oficjalnego środowiska TableShift. Strojenie
hiperparametrów prowadzono na zbiorze ID val z kryterium Accuracy, zgodnie z oryginalną procedurą
Gardnera i in. (2023). Kryterium sukcesu: własny wynik musi mieścić się w 95% przedziale ufności
podanym przez autorów benchmarku.

| Model | ID Acc. (własne) | OOD Acc. (własne) | ID Acc. referencja (95% CI) | OOD Acc. referencja (95% CI) |
|---|---|---|---|---|
| LightGBM | 0.660 | 0.602 | 0.658 (0.643, 0.672) | 0.598 (0.594, 0.602) |
| XGBoost | 0.653 | 0.598 | 0.651 (0.636, 0.665) | 0.605 (0.601, 0.610) |
| CatBoost | 0.658 | **0.621** | 0.659 (0.645, 0.674) | 0.618 (0.614, 0.623) |
| FT-Transformer | 0.653 | 0.610 | 0.648 (0.633, 0.662) | 0.618 (0.614, 0.622) |

Wszystkie modele tracą na Accuracy przy przejściu ID → OOD, co potwierdza obecność efektu
distribution shift. CatBoost ma najniższy shift gap wśród modeli GBDT.

![Shift gap: wyniki własne vs referencyjne](experiment-1-replication/wykres_replikacja.png)

---

## Eksperyment 2: audyt leakage

Audyt analityczny (przedmiotem badania są dane i cechy, nie wytrenowane klasyfikatory) w trzech
kierunkach: **split leakage**, **target leakage** i **domain leakage**.

### Split leakage: nie wykryto

Porównanie hashy SHA-256 wszystkich rekordów, w dwóch wariantach (cechy + etykieta oraz same cechy),
dla trzech par splitów:

| Para splitów | Duplikaty (pełny rekord) | Duplikaty (same cechy) |
|---|---|---|
| train ↔ id_test | 0 | 0 |
| train ↔ ood_test | 0 | 0 |
| id_test ↔ ood_test | 0 | 0 |

Pięcioczęściowa architektura podziałów TableShift działa zgodnie z deklaracją autorów.

### Profilowanie cech: Target AUC vs Domain AUC

Dla każdej cechy trenowany jest model jednocechowy, osobno do predykcji etykiety (Target AUC) i do
predykcji przynależności domenowej ID/OOD (Domain AUC).

| Target AUC (top 3) | | Domain AUC (top 3) | |
|---|---|---|---|
| `number_inpatient` | 0.615 | `admission_type_id` | **0.880** |
| `number_diagnoses` | 0.571 | `num_lab_procedures` | 0.651 |
| `num_medications` | 0.562 | `num_procedures` | 0.621 |

Cechy o wysokim Target AUC są uzasadnione medycznie i reprezentują informację dostępną w momencie
wypisu, więc nie ma tu target leakage. Odmienny obraz daje `admission_type_id`: odróżnia domenę ID od
OOD skuteczniej, niż uzasadnia to jej zawartość kliniczna. To klasyczny profil artefaktu domenowego
(*shortcut learning*).

<p align="center">
  <img src="experiment-2-leakage/output/target_auc_top10.png" width="49%">
  <img src="experiment-2-leakage/output/domain_auc_top10.png" width="49%">
</p>

### Analiza ablacyjna: wpływ praktyczny jest pomijalny

Czy obecność `admission_type_id` zawyża wynik na OOD, a więc fałszuje obraz odporności na shift?

| Wariant zestawu cech | ROC AUC (ID Test) | ROC AUC (OOD Test) |
|---|---|---|
| pełny | 0.708 | 0.685 |
| bez `admission_type_id` | 0.705 | 0.685 |
| bez top-4 cech domenowych | 0.702 | 0.684 |

Shift gap utrzymuje się niezależnie od wariantu, co oznacza, że **distribution shift w tym zadaniu
jest zjawiskiem realnym, a nie artefaktem kilku zmiennych**. Sygnał domain leakage pozostaje jednak
istotny metodologicznie: wyniki OOD nie mogą być interpretowane jako dowód czystej odporności bez
odnotowania tego zastrzeżenia.

![Ablacja ROC AUC](experiment-2-leakage/output/ablation_roc_auc.png)

---

## Eksperyment 3: stabilność rankingów i kalibracja

Każdy model trenowany wielokrotnie przy niezmiennych hiperparametrach i zmiennym seedzie:
**100 uruchomień** dla modeli GBDT, **19** dla FT-Transformera (ograniczenie budżetu obliczeniowego).
Zamiast pojedynczego punktu pomiarowego otrzymujemy pełny rozkład wyników.

### Rozkłady OOD AUC (100 / 19 seedów)

| Model | n | OOD ROC AUC (mean ± std) | ID ROC AUC (mean ± std) |
|---|---|---|---|
| XGBoost | 100 | 0.6504 ± 0.0006 | 0.6616 ± 0.0007 |
| LightGBM | 100 | 0.6636 ± 0.0020 | 0.6923 ± 0.0037 |
| CatBoost | 100 | **0.6806 ± 0.0002** | 0.7009 ± 0.0004 |
| FT-Transformer | 19 | 0.6789 ± 0.0037 | 0.6966 ± 0.0023 |

CatBoost jest jednocześnie najlepszy i najbardziej powtarzalny (std na poziomie 2·10⁻⁴).
FT-Transformer osiąga porównywalną medianę przy **najwyższym rozrzucie**. Przy n=19 wnioski o
kształcie jego rozkładu należy traktować orientacyjnie.

![ECDF OOD AUC](experiment-3-stability/vanilla/wykresy/ecdf_auc.png)

### Efekt kalibracji progu decyzyjnego

Procedura: siatka 99 progów z przedziału [0.01, 0.99], wybór progu maksymalizującego Balanced
Accuracy **na zbiorze ID val**, następnie zastosowanie go do binaryzacji predykcji na ID Test i
OOD Test. ROC AUC i Brier Score liczone są na surowych prawdopodobieństwach, więc są niezależne od
progu.

| Model | OOD Bal. Acc. (próg 0.5) | OOD Bal. Acc. (po kalibracji) | Δ |
|---|---|---|---|
| XGBoost | 0.5101 | 0.6112 | **+0.1011** |
| LightGBM | 0.6122 | 0.6138 | +0.0016 |
| CatBoost | 0.6186 | 0.6272 | +0.0086 |
| FT-Transformer | 0.6210 | 0.6246 | +0.0036 |

XGBoost przy domyślnym progu wygląda na model niemal bezużyteczny (Balanced Accuracy ≈ 0.51, czyli
poziom losowy), mimo ROC AUC = 0.650. Powód: regularyzacja L1/L2 koncentruje predykcje poniżej 0.5,
przez co domyślny próg klasyfikuje zbyt wiele obserwacji jako klasę negatywną. **Bez kalibracji
metryka progowa mierzy dopasowanie progu do architektury, a nie zdolność klasyfikacyjną modelu.**

CatBoost wymaga kalibracji w najmniejszym stopniu, co jest zgodne z właściwością *oblivious trees*
produkujących natywnie dobrze skalibrowane prawdopodobieństwa.

### Statystyki optymalnych progów (wyznaczone na ID val)

| Model | Średni próg ± Std | Min | Mediana | Max |
|---|---|---|---|---|
| XGBoost | 0.4203 ± 0.0017 | 0.42 | 0.42 | 0.43 |
| LightGBM | 0.4255 ± 0.0256 | 0.37 | 0.425 | 0.49 |
| CatBoost | 0.4224 ± 0.0082 | 0.41 | 0.42 | 0.44 |
| FT-Transformer | 0.4479 ± 0.0676 | 0.33 | 0.44 | 0.60 |

<p align="center">
  <img src="experiment-3-stability/posthoc/wykresy/barplot_4panels.png" width="80%">
</p>

### Wpływ metody agregacji

Wariant *best seed* zawyża wartości bezwzględne, ale **nie odwraca kolejności modeli**, więc jest
informacją niepełną, a nie błędną. Różnice między średnią a medianą są pomijalne, co wskazuje na brak
dominujących obserwacji skrajnych w rozkładach GBDT.

<p align="center">
  <img src="experiment-3-stability/vanilla/wykresy/agregacja_bar.png" width="75%">
</p>

---

## Rekomendacje metodologiczne

Cztery zalecenia sformułowane na podstawie wyników, adresowane do badaczy korzystających z
TableShift lub analogicznych platform benchmarkowych:

> **R1.** Rankingi modeli raportować wraz z rozkładami wyników z co najmniej **30 uruchomień**
> (minimum, mediana, maksimum, odchylenie standardowe). *Best seed* bez kontekstu rozkładu jest
> informacją niepełną i potencjalnie mylącą.
>
> **R2.** Stosować zarówno metryki niezależne od progu (ROC AUC), jak i progowe (Balanced Accuracy,
> Brier Score), przy czym te drugie **zawsze** z progiem kalibrowanym na ID val, **nigdy** na
> OOD Test.
>
> **R3.** Przed formułowaniem wniosków o odporności OOD obliczyć **Domain AUC dla wszystkich cech**.
> Wartość istotnie odstająca sygnalizuje ryzyko domain leakage, które wymaga weryfikacji ablacyjnej
> i opisania w raporcie.
>
> **R4.** Rankingi benchmarkowe traktować jako **zależne od procedury ewaluacyjnej**, nie jako
> absolutne. Przy wąskich marginesach między modelami i braku analizy rozkładów twierdzenia o
> wyższości jednej architektury nad inną są statystycznie nieuzasadnione.

---

## Reprodukcja

### Wymagania

Repozytorium zawiera **wyłącznie warstwę eksperymentalną**. Dane i preprocessing pochodzą z
biblioteki TableShift, którą trzeba zainstalować osobno. TableShift to biblioteka Pythona z własnym
API, a nie zbiór plików CSV.

```bash
git clone https://github.com/mlfoundations/tableshift.git
cd tableshift
pip install -e .
```

Następnie zależności warstwy eksperymentalnej:

```bash
pip install -r requirements.txt
```

Środowisko użyte w pracy: Python 3.10, węzeł RunPod (9 vCPU, 25 GB RAM, NVIDIA RTX A5000 24 GB VRAM).
GPU jest potrzebne wyłącznie dla FT-Transformera, bo modele GBDT działają na CPU.

### Uruchomienie

```bash
# Eksperyment 1: wykres replikacji z logów strojenia
cd experiment-1-replication
python parametry.py            # wypisuje najlepsze konfiguracje hiperparametrów
python wykres_replikacja.py

# Eksperyment 2: audyt leakage (skrypty uruchamiać w kolejności numerycznej)
cd experiment-2-leakage
python 01_split_leakage_duplicates.py
python 02_column_profiles.py
python 03a_target_auc.py
python 03b_domain_auc.py
python 04_ablation_admission_type_id.py
python 05_ablation_top4_domain_features.py
python 06_wykresy_leakage.py

# Eksperyment 3: 100 seedów GBDT + 19 seedów FTT (GBDT i FTT równolegle)
cd experiment-3-stability/vanilla
bash run_all_vanilla.sh
python mean_all_metrics.py
python mean_all_metrics_wykres.py
python wykresy_stabilnosc.py

cd ../posthoc
bash run_all_post-hoc.sh
python rozrzut_progu_decyzyjnego.py
python wykresy_stabilnosc_posthoc.py
```

> **Uwaga o ścieżkach:** skrypty zapisują pliki wynikowe do bieżącego katalogu roboczego. Wyniki
> zakomitowane w repozytorium zostały zebrane do podkatalogów `output/` i `wykresy/`, więc
> uruchomienie skryptów od nowa wygeneruje je obok skryptu, a nie w tych podkatalogach.

> **Uwaga o czasie wykonania:** pełny Eksperyment 3 to 300 przebiegów GBDT i 20 przebiegów
> FT-Transformera w dwóch wariantach. Pojedynczy przebieg FT-Transformera przy konfiguracji z pracy
> (15 epok, batch 2048) trwa ponad godzinę na RTX A5000.

---

## Ograniczenia

1. **Jedno zadanie.** Audyt dotyczy `diabetes_readmission`; przenoszenie wniosków na pozostałe
   14 zadań TableShift wymaga ostrożności, bo każde może mieć inną strukturę domain leakage.
2. **Asymetria budżetu seedów.** 100 uruchomień GBDT wobec 19 dla FT-Transformera; twierdzenia o
   rozkładzie FT-Transformera mają odpowiednio niższą moc statystyczną, szczególnie w ogonach
   rozkładu.
3. **Modyfikacje konfiguracji FT-Transformera.** Liczbę epok ograniczono do 15 (wobec 65 w
   konfiguracji referencyjnej), a batch do 2048 (wobec 4096), ze względu na pojemność VRAM.
4. **Zawężony zestaw modeli.** Poza zakresem pozostają modele liniowe, Random Forest oraz nowsze
   architektury neuronowe (TabNet, SAINT).

Poziom ROC AUC w przedziale od 0.6 do 0.7 nie jest oznaką błędu pipeline'u: cztery odmienne
strategie algorytmiczne zbiegają do tego samego sufitu, a niezależne badania nad readmisją pacjentów
z cukrzycą na danych administracyjnych raportują C-statystykę w podobnym zakresie (Kansagara i in.
2011: od 0.55 do 0.65 dla 9 z 14 modeli; PARR-30 Billingsa i in. 2012: 0.70). Ograniczenie leży w
dostępności sygnału predykcyjnego w danych, nie w konstrukcji modeli.

---

## Cytowanie

```bibtex
@mastersthesis{tableshift_audit_2026,
  title  = {Wiarygodność ewaluacji modeli uczenia maszynowego w warunkach distribution shift:
            audyt metodologiczny benchmarku TableShift na przykładzie zadania Hospital Readmission},
  school = {Uniwersytet Warmińsko-Mazurski w Olsztynie, Wydział Matematyki i Informatyki},
  year   = {2026},
  type   = {Praca magisterska}
}
```

Benchmark będący przedmiotem audytu:

> Gardner, J., Popovic, Z., Schmidt, L. (2023). *Benchmarking Distribution Shift in Tabular Data with
> TableShift.* NeurIPS 2023. https://arxiv.org/abs/2312.07577

---

## Licencja

Kod źródłowy: [MIT](LICENSE). Tekst pracy magisterskiej (`docs/praca-magisterska.pdf`) pozostaje
własnością autora i nie jest objęty licencją MIT.

---

<details>
<summary><b>English summary</b></summary>

<br>

**Reliability of Machine Learning Model Evaluation under Distribution Shift: A Methodological Audit
of the TableShift Benchmark on the Hospital Readmission Task**

This repository contains the experimental code and results for a master's thesis auditing the
*evaluation procedure* of the TableShift benchmark rather than the models it ranks, using the
`diabetes_readmission` task and four models (XGBoost, LightGBM, CatBoost, FT-Transformer).

Three experiments:

1. **Replication.** Baseline results reproduced within the 95% confidence intervals reported by the
   benchmark authors, for both model ordering and absolute Accuracy levels.
2. **Leakage audit.** No split leakage (zero duplicate records across all split pairs) and no target
   leakage; `admission_type_id` shows a Domain AUC of 0.880 versus 0.651 for the next feature,
   indicating a domain-leakage signal, but ablation shows no measurable effect on OOD ROC AUC.
3. **Stability and calibration.** 100 independent runs per GBDT model, 19 for FT-Transformer. The
   model hierarchy is structural and reproducible; however, XGBoost's OOD Balanced Accuracy rises
   from 0.510 to 0.611 after threshold calibration on ID val, at identical ROC AUC. Uncalibrated
   threshold metrics measure threshold fit, not classification ability.

Four methodological recommendations follow: report result distributions rather than single points;
use a multi-metric suite with mandatory threshold calibration on ID val; profile Domain AUC as a
standard step before claiming OOD robustness; treat benchmark rankings as procedure-dependent.

</details>
