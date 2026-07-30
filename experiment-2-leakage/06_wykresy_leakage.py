import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# Rysunek 2: dziesięć cech najsilniej związanych z etykietą.
df_target = pd.read_csv("leakage_step3A_single_feature_target_auc.csv").head(10)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=df_target, x='max_auc', y='column', hue='column', palette='Blues_r', legend=False, ax=ax)
ax.set_title("Wartość Target AUC dla poszczególnych cech (Top 10)", fontsize=14, pad=15)
ax.set_xlabel("Maksymalne AUC docelowe", fontsize=12)
ax.set_ylabel("Nazwa cechy", fontsize=12)
ax.set_xlim(0, 0.7)

for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}", 
                (p.get_width() + 0.01, p.get_y() + p.get_height() / 2.), 
                ha='left', va='center', fontsize=11)

plt.tight_layout()
plt.savefig("target_auc_top10.png", dpi=300)
plt.close()

# Rysunek 3: te same dziesięć pozycji, ale dla sygnału domenowego. Oś do 1.0,
# bo w odróżnieniu od Target AUC wartości sięgają tu blisko maksimum.
df_domain = pd.read_csv("leakage_step3B_single_feature_domain_auc.csv").head(10)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=df_domain, x='domain_auc', y='column', hue='column', palette='Reds_r', legend=False, ax=ax)
ax.set_title("Wartość Domain AUC dla poszczególnych cech (Top 10)", fontsize=14, pad=15)
ax.set_xlabel("AUC domeny (ID vs OOD)", fontsize=12)
ax.set_ylabel("Nazwa cechy", fontsize=12)
ax.set_xlim(0, 1.0)

for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}", 
                (p.get_width() + 0.01, p.get_y() + p.get_height() / 2.), 
                ha='left', va='center', fontsize=11)

plt.tight_layout()
plt.savefig("domain_auc_top10.png", dpi=300)
plt.close()

# Rysunek 4: wynik ablacji. Zawężona oś Y, bo różnice między wariantami są
# rzędu 0.005 i przy pełnej skali byłyby nieodróżnialne.
df_ablation = pd.read_csv("leakage_step5_ablation_top4_domain_features.csv")

variant_map = {
    'full': 'Pełny model',
    'drop_admission_type_id': 'Usunięto admission_type_id',
    'drop_top4_domain_features': 'Usunięto top 4 cechy domeny'
}
df_ablation['variant'] = df_ablation['variant'].map(variant_map)
df_ablation['split'] = df_ablation['split'].map({'id_test': 'ID Test', 'ood_test': 'OOD Test'})

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=df_ablation, x='variant', y='roc_auc', hue='split', palette='Set2', ax=ax)
ax.set_title("Wpływ usunięcia potencjalnie nieszczelnych cech na ROC AUC", fontsize=14, pad=15)
ax.set_xlabel("Wariant modelu", fontsize=12)
ax.set_ylabel("ROC AUC", fontsize=12)
ax.set_ylim(0.6, 0.75)
ax.legend(title='Zbiór ewaluacyjny', loc='upper right')

for p in ax.patches:
    ax.annotate(f"{p.get_height():.3f}", 
                (p.get_x() + p.get_width() / 2., p.get_height() + 0.002), 
                ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig("ablation_roc_auc.png", dpi=300)
plt.close()

print("Wykresy zostały wygenerowane i zapisane jako pliki PNG.")