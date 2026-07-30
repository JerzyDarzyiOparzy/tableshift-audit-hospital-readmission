import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
import os

df_ftt  = pd.read_csv('results_stability_ftt_vanilla.csv')
df_gbdt = pd.read_csv('results_stability_gbdt_vanilla.csv')

df = pd.concat([df_ftt, df_gbdt], ignore_index=True)

# Normalizacja nagłówków po złączeniu: gdyby wykonać ją wcześniej, concat i tak
# potraktowałby różniące się wielkością liter nazwy jako osobne kolumny.
df.columns = df.columns.str.strip().str.lower()

metrics_pairs = {
    'ROC AUC':       ('id_auc',   'ood_auc'),
    'Accuracy':      ('id_acc',   'ood_acc'),
    'Bal. Accuracy': ('id_bacc',  'ood_bacc'),
    'Brier Score':   ('id_brier', 'ood_brier'),
}

model_order = ['xgb', 'lightgbm', 'catboost', 'ft_transformer']
model_names = {
    'xgb':            'XGBoost',
    'lightgbm':       'LightGBM',
    'catboost':       'CatBoost',
    'ft_transformer': 'FT-Transformer',
}

rows = []
for model in model_order:
    sub = df[df['model'] == model]
    row = {'model': model_names[model]}
    for label, (id_col, ood_col) in metrics_pairs.items():
        row[f'{label} ID mean']  = sub[id_col].mean()
        row[f'{label} ID std']   = sub[id_col].std()
        row[f'{label} OOD mean'] = sub[ood_col].mean()
        row[f'{label} OOD std']  = sub[ood_col].std()
    rows.append(row)

agg = pd.DataFrame(rows).set_index('model')

print("=== TABELA ZBIORCZA (mean ± std) ===")
for label in metrics_pairs:
    print(f"\n{label}:")
    for model in model_names.values():
        id_m  = agg.loc[model, f'{label} ID mean']
        id_s  = agg.loc[model, f'{label} ID std']
        ood_m = agg.loc[model, f'{label} OOD mean']
        ood_s = agg.loc[model, f'{label} OOD std']
        print(f"  {model:18s}  ID: {id_m:.4f} ± {id_s:.4f}   OOD: {ood_m:.4f} ± {ood_s:.4f}")

# Brier Score jako jedyny jest miarą błędu, więc rangi liczymy dla niego odwrotnie.
ascending_map = {
    'ROC AUC':       False,
    'Accuracy':      False,
    'Bal. Accuracy': False,
    'Brier Score':   True,
}

ranks = pd.DataFrame(index=list(model_names.values()))
for label in metrics_pairs:
    col = f'{label} OOD mean'
    ranks[label] = agg[col].rank(ascending=ascending_map[label]).astype(int)

print("\n=== RANKINGI OOD (1 = najlepszy) ===")
print(ranks)

os.makedirs('output', exist_ok=True)
agg.to_csv('output/aggregated_metrics.csv')
ranks.to_csv('output/ood_rankings.csv')

models_display  = list(model_names.values())
metrics_display = list(metrics_pairs.keys())

ranks_matrix = ranks.loc[models_display, metrics_display].values

text_matrix = []
for i, model in enumerate(models_display):
    row = []
    for j, label in enumerate(metrics_display):
        mean_val = agg.loc[model, f'{label} OOD mean']
        std_val  = agg.loc[model, f'{label} OOD std']
        row.append(
            f"<b>#{ranks_matrix[i,j]}</b><br>"
            f"{mean_val:.4f}<br>"
            f"±{std_val:.4f}"
        )
    text_matrix.append(row)

colorscale = [
    [0.00, '#1a5276'],
    [0.33, '#2e86c1'],
    [0.66, '#7fb3d3'],
    [1.00, '#d6eaf8'],
]

fig = go.Figure(data=go.Heatmap(
    z=ranks_matrix,
    x=metrics_display,
    y=models_display,
    text=text_matrix,
    texttemplate="%{text}",
    textfont=dict(size=13),
    colorscale=colorscale,
    showscale=True,
    colorbar=dict(
        title=dict(text="Pozycja", side="right"),
        tickvals=[1, 2, 3, 4],
        ticktext=['1 (best)', '2', '3', '4 (worst)'],
        thickness=15,
    ),
    zmin=1, zmax=4,
))

fig.update_layout(
    title={
        "text": (
            "Ranking modeli na OOD Test wg metryki ewaluacyjnej"
            "<br><span style='font-size: 15px; font-weight: normal;'>"
            "mean ± std | 100 seedów GBDT, 19 seedów FT-Transformer</span>"
        )
    },
    xaxis=dict(title_text='Metryka',  tickfont=dict(size=13), side='bottom'),
    yaxis=dict(title_text='Model',    tickfont=dict(size=13), autorange='reversed'),
    margin=dict(t=110, b=70, l=140, r=110),
    height=360,
    width=740,
    plot_bgcolor='white',
    paper_bgcolor='white',
)

fig.write_image("output/heatmap_ood_rankings.png")
with open("output/heatmap_ood_rankings.png.meta.json", "w") as f:
    json.dump({
        "caption": "Ranking modeli (OOD Test) wg metryki, mean ± std",
        "description": (
            "Heatmapa rankingów OOD: 4 modele × 4 metryki. "
            "Ciemniejszy kolor = lepsza pozycja. "
            "Komórki: numer rangi, średnia, odchylenie standardowe."
        )
    }, f)

print("\nZapisano: output/heatmap_ood_rankings.png")
print("Zapisano: output/aggregated_metrics.csv")
print("Zapisano: output/ood_rankings.csv")