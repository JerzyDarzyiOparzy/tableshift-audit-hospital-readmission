import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df_gbdt = pd.read_csv("results_stability_gbdt_vanilla.csv")
df_ftt = pd.read_csv("results_stability_ftt_vanilla.csv")

df_gbdt['model_variant'] = df_gbdt['model']
df_ftt['model_variant'] = df_ftt['model']

df = pd.concat([df_gbdt, df_ftt], ignore_index=True)


# Rozkłady wyników: boxplot pokazuje rozrzut, ECDF stochastyczną dominację modeli.
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='model_variant', y='ood_auc', hue='model_variant', palette='Set2', legend=False)
plt.title('Rozkład wyników OOD AUC w zależności od seeda', fontsize=14, pad=15)
plt.xlabel('Model', fontsize=12)
plt.ylabel('OOD AUC', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('boxplot_wyniki.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
sns.ecdfplot(data=df, x='ood_auc', hue='model_variant', palette='Set1', linewidth=2)
plt.title('Dystrybuanta empiryczna (ECDF) OOD AUC\nPokazuje stochastyczną dominację modeli w poprzek 100 seedów', fontsize=14, pad=15)
plt.xlabel('OOD AUC', fontsize=12)
plt.ylabel('Prawdopodobieństwo skumulowane', fontsize=12)
plt.tight_layout()
plt.savefig('ecdf_auc.png', dpi=300)
plt.close()


# Wpływ doboru metryki na ranking. Brier sortowany rosnąco, bo niższy jest lepszy.
df_mean = df.groupby('model_variant')[['ood_auc', 'ood_acc', 'ood_bacc', 'ood_brier']].mean().reset_index()

df_mean['rank_auc'] = df_mean['ood_auc'].rank(ascending=False)
df_mean['rank_acc'] = df_mean['ood_acc'].rank(ascending=False)
df_mean['rank_bacc'] = df_mean['ood_bacc'].rank(ascending=False)
df_mean['rank_brier'] = df_mean['ood_brier'].rank(ascending=True)

df_ranks = df_mean.melt(id_vars='model_variant',
                        value_vars=['rank_auc', 'rank_acc', 'rank_bacc', 'rank_brier'],
                        var_name='Metryka', value_name='Średnia Ranga')
df_ranks['Metryka'] = df_ranks['Metryka'].map({
    'rank_auc': 'AUC', 'rank_acc': 'Accuracy', 
    'rank_bacc': 'Balanced Acc', 'rank_brier': 'Brier Score'
})

plt.figure(figsize=(10, 6))
sns.barplot(data=df_ranks, x='model_variant', y='Średnia Ranga', hue='Metryka', palette='viridis')
plt.title('Przesunięcia w rankingach modeli w zależności od wybranej metryki', fontsize=14, pad=15)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Ranga (1 = najlepszy)', fontsize=12)
plt.gca().invert_yaxis()
plt.legend(title='Metryka', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('rangi_metryki_bar.png', dpi=300)
plt.close()

# Cztery sposoby sprowadzenia 100 seedów do jednej liczby. Porównanie pokazuje,
# ile raportowany wynik zawdzięcza samej metodzie agregacji.
aggs = df.groupby('model_variant')['ood_auc'].agg(
    Mean='mean',
    Median='median',
    Best_Seed='max'
).reset_index()

top5_mean = df.groupby('model_variant').apply(
    lambda x: x.nlargest(5, 'ood_auc')['ood_auc'].mean()
).reset_index(name='Top-5 Mean')

df_aggs = pd.merge(aggs, top5_mean, on='model_variant')
df_aggs_melt = df_aggs.melt(id_vars='model_variant', 
                            value_vars=['Mean', 'Median', 'Best_Seed', 'Top-5 Mean'],
                            var_name='Metoda Agregacji', value_name='OOD AUC')

plt.figure(figsize=(10, 6))
sns.barplot(data=df_aggs_melt, x='model_variant', y='OOD AUC', hue='Metoda Agregacji', palette='Set3')
plt.title('Wynik globalny OOD AUC w zależności od obranej metody agregacji', fontsize=14, pad=15)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Zagregowane OOD AUC', fontsize=12)
plt.legend(title='Metoda Agregacji', bbox_to_anchor=(1.05, 1), loc='upper left')

# Oś przycięta do zakresu danych: różnice między metodami agregacji są rzędu
# 0.005 i przy skali od zera byłyby nieczytelne.
min_val = df_aggs_melt['OOD AUC'].min() * 0.99
max_val = df_aggs_melt['OOD AUC'].max() * 1.01
plt.ylim(min_val, max_val)

plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('agregacja_bar.png', dpi=300)
plt.close()


# Generalization gap: każdy punkt to jeden seed. Odległość od prostej y=x
# pokazuje, ile model traci przy przejściu z ID na OOD.
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='id_auc', y='ood_auc', hue='model_variant', 
                palette='Set1', alpha=0.6, edgecolor=None, s=50)

min_auc = min(df['id_auc'].min(), df['ood_auc'].min()) - 0.01
max_auc = max(df['id_auc'].max(), df['ood_auc'].max()) + 0.01
plt.plot([min_auc, max_auc], [min_auc, max_auc], 'k--', alpha=0.6, label='Idealna generalizacja (y=x)')

plt.title('Różnica między skutecznością na zbiorze walidacyjnym (ID) a testowym (OOD)', 
          fontsize=14, pad=15)
plt.xlabel('ID AUC (Zbiór walidacyjny)', fontsize=12)
plt.ylabel('OOD AUC (Zbiór testowy - nowi pacjenci)', fontsize=12)

handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(handles=handles, labels=labels, bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('id_vs_ood_gap.png', dpi=300)
plt.close()

print("Done :)")