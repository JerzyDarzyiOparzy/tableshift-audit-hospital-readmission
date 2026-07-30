import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Porównanie wymaga obu wariantów naraz, więc dane vanilla czytamy z katalogu obok.
ftt_post     = pd.read_csv("results_stability_ftt_post-hoc.csv")
ftt_vanilla  = pd.read_csv("../vanilla/results_stability_ftt_vanilla.csv")
gbdt_post    = pd.read_csv("results_stability_gbdt_post-hoc.csv")
gbdt_vanilla = pd.read_csv("../vanilla/results_stability_gbdt_vanilla.csv")

ftt_post["variant"]     = "post-hoc"
ftt_vanilla["variant"]  = "vanilla"
gbdt_post["variant"]    = "post-hoc"
gbdt_vanilla["variant"] = "vanilla"

# Wariant vanilla nie zapisuje progu, a concat wymaga zgodnego zestawu kolumn.
for df in [ftt_vanilla, gbdt_vanilla]:
    if "best_thresh" not in df.columns:
        df["best_thresh"] = pd.NA

df = pd.concat([ftt_post, ftt_vanilla, gbdt_post, gbdt_vanilla], ignore_index=True)

model_map = {
    "xgb":            "XGBoost",
    "lightgbm":       "LightGBM",
    "catboost":       "CatBoost",
    "ft_transformer": "FT-Transformer"
}
df["model"] = df["model"].replace(model_map)

plot_df = df[["model", "seed", "variant",
              "id_acc",  "ood_acc",
              "id_bacc", "ood_bacc",
              "ood_brier"]].copy()

# Categorical utrwala kolejność modeli i wariantów w tabeli oraz na wykresach.
model_order   = ["XGBoost", "LightGBM", "CatBoost", "FT-Transformer"]
variant_order = ["vanilla", "post-hoc"]

plot_df["model"]   = pd.Categorical(plot_df["model"],   categories=model_order,   ordered=True)
plot_df["variant"] = pd.Categorical(plot_df["variant"], categories=variant_order, ordered=True)

summary = (
    plot_df
    .groupby(["model", "variant"], observed=False, as_index=False)
    .agg(
        mean_id_acc   =("id_acc",    "mean"),
        std_id_acc    =("id_acc",    "std"),
        mean_ood_acc  =("ood_acc",   "mean"),
        std_ood_acc   =("ood_acc",   "std"),
        mean_id_bacc  =("id_bacc",   "mean"),
        std_id_bacc   =("id_bacc",   "std"),
        mean_ood_bacc =("ood_bacc",  "mean"),
        std_ood_bacc  =("ood_bacc",  "std"),
        mean_ood_brier=("ood_brier", "mean"),
        std_ood_brier =("ood_brier", "std"),
        n_runs        =("seed",      "count")
    )
)
summary = summary.sort_values(["model", "variant"]).reset_index(drop=True)

def get(col, variant):
    return summary[summary["variant"] == variant][col].values

# Tabela 10.1 z pracy: tylko OOD, bo tam efekt kalibracji jest największy.
summary["BACC_str"]  = summary.apply(
    lambda r: f"{r['mean_ood_bacc']:.4f} ± {r['std_ood_bacc']:.4f}", axis=1)
summary["Brier_str"] = summary.apply(
    lambda r: f"{r['mean_ood_brier']:.4f} ± {r['std_ood_brier']:.4f}", axis=1)

pivot_df = summary.pivot(index="model", columns="variant",
                         values=["BACC_str", "Brier_str"])
pivot_df.columns = [
    "OOD BAcc (vanilla)", "OOD BAcc (post-hoc)",
    "OOD Brier (vanilla)", "OOD Brier (post-hoc)"
]
pivot_df = pivot_df.reset_index()
pivot_df.columns.name = None

pivot_df.to_csv("table_10_1_pivoted_OOD.csv", index=False, encoding="utf-8-sig")
print("\nTabela 10.1:")
print(pivot_df.to_markdown(index=False))

colors = {"vanilla": "#ef6f6c", "post-hoc": "#465775"}
x     = np.arange(len(model_order))
width = 0.35

fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)

panels = [
    (axes[0, 0], "mean_id_acc",   "std_id_acc",
     "ID Accuracy",           "Accuracy"),
    (axes[0, 1], "mean_ood_acc",  "std_ood_acc",
     "OOD Accuracy",          "Accuracy"),
    (axes[1, 0], "mean_id_bacc",  "std_id_bacc",
     "ID Balanced Accuracy",  "Balanced Accuracy"),
    (axes[1, 1], "mean_ood_bacc", "std_ood_bacc",
     "OOD Balanced Accuracy", "Balanced Accuracy"),
]

for ax, mean_col, std_col, title, ylabel in panels:
    v_vals = get(mean_col, "vanilla")
    v_stds = get(std_col,  "vanilla")
    p_vals = get(mean_col, "post-hoc")
    p_stds = get(std_col,  "post-hoc")

    ax.bar(x - width/2, v_vals, width, yerr=v_stds, capsize=4,
           color=colors["vanilla"],  label="vanilla",  zorder=3)
    ax.bar(x + width/2, p_vals, width, yerr=p_stds, capsize=4,
           color=colors["post-hoc"], label="post-hoc", zorder=3)

    ax.set_title(title, fontsize=15, fontweight='bold', pad=8)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(model_order, rotation=15, ha='right', fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)

    # Oś przycięta do zakresu danych, bo różnice między wariantami są rzędu 0.01
    # i przy skali od zera byłyby niewidoczne.
    _min = min((v_vals - v_stds).min(), (p_vals - p_stds).min())
    _max = max((v_vals + v_stds).max(), (p_vals + p_stds).max())
    _m   = (_max - _min) * 0.10
    ax.set_ylim(_min - _m, _max + _m)

    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=11)

fig.suptitle(
    "Porównanie wariantów vanilla vs post-hoc (ID i OOD)",
    y=1.06, fontsize=20, fontweight='bold'
)

plt.tight_layout()
plt.savefig("barplot_4panels.png", bbox_inches="tight", dpi=300)
plt.show()