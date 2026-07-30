import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

agg = pd.read_csv('output/aggregated_metrics.csv', index_col=0)

metrics = {
    'ROC AUC':       ('ROC AUC ID mean',       'ROC AUC ID std',
                      'ROC AUC OOD mean',      'ROC AUC OOD std'),
    'Accuracy':      ('Accuracy ID mean',       'Accuracy ID std',
                      'Accuracy OOD mean',      'Accuracy OOD std'),
    'Bal. Accuracy': ('Bal. Accuracy ID mean',  'Bal. Accuracy ID std',
                      'Bal. Accuracy OOD mean', 'Bal. Accuracy OOD std'),
    'Brier Score':   ('Brier Score ID mean',    'Brier Score ID std',
                      'Brier Score OOD mean',   'Brier Score OOD std'),
}

model_order = ['XGBoost', 'LightGBM', 'CatBoost', 'FT-Transformer']
colors = {'ID': '#8fd694', 'OOD': '#ff8811'}

x = np.arange(len(model_order))
width = 0.35

fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
axes = axes.flatten()

for ax, (metric_name, (id_mean_col, id_std_col, ood_mean_col, ood_std_col)) \
        in zip(axes, metrics.items()):

    id_means  = agg.loc[model_order, id_mean_col].values
    id_stds   = agg.loc[model_order, id_std_col].values
    ood_means = agg.loc[model_order, ood_mean_col].values
    ood_stds  = agg.loc[model_order, ood_std_col].values

    ax.bar(x - width/2, id_means,  width, yerr=id_stds,
           capsize=4, color=colors['ID'],  label='ID Test',  zorder=3)
    ax.bar(x + width/2, ood_means, width, yerr=ood_stds,
           capsize=4, color=colors['OOD'], label='OOD Test', zorder=3)

    ax.set_title(metric_name, fontsize=15, fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(model_order, rotation=15, ha='right', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)

    # Zoom: 10% margines
    all_min = min((id_means  - id_stds).min(),  (ood_means - ood_stds).min())
    all_max = max((id_means  + id_stds).max(),  (ood_means + ood_stds).max())
    margin = (all_max - all_min) * 0.10
    ax.set_ylim(all_min - margin, all_max + margin)

    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=11)

fig.suptitle('Porównanie wyników ID Test vs OOD Test (mean ± std)',
             y=1.06, fontsize=20, fontweight='bold')

plt.tight_layout()
plt.savefig('output/barplot_id_ood.png', bbox_inches='tight')
plt.show()