import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

xgb_path = 'tuning-logs/tune_results_xgb_20260428.csv'
lgbm_path = 'tuning-logs/tune_results_lightgbm_20260428.csv'
ft_path = 'tuning-logs/tune_results_ft_transformer_20260428.csv'
cat_path = 'tuning-logs/tune_results_catboost_20260428.csv'

def get_best_metrics(file_path):
    """Wyniki testowe konfiguracji wybranej po Accuracy na walidacji ID.

    Wybór po zbiorze walidacyjnym, a nie po najlepszym wyniku testowym, jest
    tu istotny: inaczej porównanie z wartościami referencyjnymi straciłoby sens.
    """
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns]
    best_row = df.loc[df['validation_accuracy'].idxmax()]
    return float(best_row['id_test_accuracy']), float(best_row['ood_test_accuracy'])

xgb_id, xgb_ood = get_best_metrics(xgb_path)
lgbm_id, lgbm_ood = get_best_metrics(lgbm_path)
ft_id, ft_ood = get_best_metrics(ft_path)

# CatBoost trenowany był poza pętlą Ray Tune, więc jego log ma tylko jeden wiersz.
cat_df = pd.read_csv(cat_path)
cat_df.columns = [c.strip() for c in cat_df.columns]
cat_id = float(cat_df.iloc[0]['id_test_accuracy'])
cat_ood = float(cat_df.iloc[0]['ood_test_accuracy'])

# Wartości referencyjne przepisane z tabeli wyników TableShift dla tego zadania.
data = {
    'Model': ['XGBoost', 'LightGBM', 'CatBoost', 'FT-Transformer'],
    'ID_Paper': [0.651, 0.658, 0.659, 0.648],
    'OOD_Paper': [0.605, 0.598, 0.618, 0.618],
    'ID_Nasze': [xgb_id, lgbm_id, cat_id, ft_id],
    'OOD_Nasze': [xgb_ood, lgbm_ood, cat_ood, ft_ood]
}
df = pd.DataFrame(data)
df = df.iloc[::-1].reset_index(drop=True)  # oś Y rośnie w dół, więc odwracamy


plt.style.use('seaborn-v0_8-whitegrid')

fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)

y_pos = np.arange(len(df))
off = 0.16

color_paper = '#a3a3a3'
color_line = '#404040'
color_id = '#2c7bb6'
color_ood = '#d7191c'

# Każdy model dostaje dwie równoległe linie: referencja przerywana u góry,
# wynik własny ciągły pod nią. Długość linii to shift gap.
for i, row in df.iterrows():
    yp = i + off
    yn = i - off

    ax.plot([row['OOD_Paper'], row['ID_Paper']], [yp, yp], color=color_paper, lw=1.5, ls='--', zorder=1)
    ax.scatter(row['ID_Paper'], yp, color=color_paper, s=60, zorder=2)
    ax.scatter(row['OOD_Paper'], yp, color=color_paper, s=60, zorder=2)

    ax.plot([row['OOD_Nasze'], row['ID_Nasze']], [yn, yn], color=color_line, lw=2.5, zorder=1)
    ax.scatter(row['ID_Nasze'], yn, color=color_id, s=100, edgecolor='white', linewidth=1, zorder=3)
    ax.scatter(row['OOD_Nasze'], yn, color=color_ood, s=100, edgecolor='white', linewidth=1, zorder=3)

    ax.text(row['ID_Nasze'] + 0.003, yn, f"{row['ID_Nasze']:.3f}", va='center', ha='left', fontsize=10, weight='bold', color='black')
    ax.text(row['OOD_Nasze'] - 0.003, yn, f"{row['OOD_Nasze']:.3f}", va='center', ha='right', fontsize=10, weight='bold', color='black')
    
    gap = (row['ID_Nasze'] - row['OOD_Nasze']) * 100
    mid_x = (row['ID_Nasze'] + row['OOD_Nasze']) / 2
    ax.text(mid_x, yn + 0.06, f"gap: -{gap:.1f} p.p.", va='bottom', ha='center', fontsize=9, color=color_line, style='italic')


ax.set_yticks(y_pos)
ax.set_yticklabels(df['Model'], fontsize=12, weight='bold')
ax.set_xlabel('Dokładność (Accuracy)', fontsize=12, labelpad=10)
ax.set_title('Spadek dokładności (Shift Gap) przy przejściu z ID na OOD\nZadanie: Hospital Readmission', fontsize=14, weight='bold', pad=20)

ax.set_xlim(0.585, 0.675)
ax.set_ylim(-0.6, len(df) - 0.2)

ax.grid(True, axis='x', linestyle='-', alpha=0.3)
ax.grid(False, axis='y')
for spine in ['top', 'right', 'left']:
    ax.spines[spine].set_visible(False)

legend_handles = [
    Line2D([0], [0], color=color_line, lw=2.5, label='Replikacja (Wyniki własne)'),
    Line2D([0], [0], color=color_paper, lw=1.5, ls='--', label='TableShift (Wyniki referencyjne)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=color_id, markeredgecolor='white', markersize=10, label='Zbiór ID Test'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=color_ood, markeredgecolor='white', markersize=10, label='Zbiór OOD Test'),
]
ax.legend(handles=legend_handles, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=11)

plt.tight_layout()
plt.savefig('wykres_replikacja.png', bbox_inches='tight')
