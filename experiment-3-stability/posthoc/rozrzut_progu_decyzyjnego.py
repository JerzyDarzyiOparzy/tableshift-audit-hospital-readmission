import pandas as pd

# Tylko wariant post-hoc, bo jedynie on zapisuje kolumnę best_thresh.
ftt_post = pd.read_csv("results_stability_ftt_post-hoc.csv")
gbdt_post = pd.read_csv("results_stability_gbdt_post-hoc.csv")

df_post = pd.concat([ftt_post, gbdt_post], ignore_index=True)

model_map = {
    "xgb": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "ft_transformer": "FT-Transformer"
}
df_post["model"] = df_post["model"].replace(model_map)

# Categorical utrwala kolejność modeli w tabeli, niezależnie od kolejności wierszy w CSV.
model_order = ["XGBoost", "LightGBM", "CatBoost", "FT-Transformer"]
df_post["model"] = pd.Categorical(df_post["model"], categories=model_order, ordered=True)

# Interesuje nas rozrzut progu między seedami: wysokie std oznacza, że optymalny
# próg danej architektury zależy od inicjalizacji, a nie jest jej stałą cechą.
thresh_summary = (
    df_post
    .groupby("model", observed=False, as_index=False)
    .agg(
        mean_thresh=("best_thresh", "mean"),
        std_thresh=("best_thresh", "std"),
        min_thresh=("best_thresh", "min"),
        median_thresh=("best_thresh", "median"),
        max_thresh=("best_thresh", "max")
    )
)

thresh_summary = thresh_summary.sort_values("model").reset_index(drop=True)

table_display = pd.DataFrame()
table_display["Model"] = thresh_summary["model"]
table_display["Średni próg ± Std"] = (
    thresh_summary["mean_thresh"].map("{:.4f}".format) 
    + " ± " + 
    thresh_summary["std_thresh"].map("{:.4f}".format)
)
table_display["Minimum"] = thresh_summary["min_thresh"].map("{:.4f}".format)
table_display["Mediana"] = thresh_summary["median_thresh"].map("{:.4f}".format)
table_display["Maksimum"] = thresh_summary["max_thresh"].map("{:.4f}".format)

# utf-8-sig, żeby Excel poprawnie odczytał polskie znaki w nagłówkach.
table_display.to_csv("table_thresh_spread.csv", index=False, encoding="utf-8-sig")

print("\nTabela rozrzutu progu decyzyjnego (post-hoc):")
print(table_display.to_markdown(index=False))