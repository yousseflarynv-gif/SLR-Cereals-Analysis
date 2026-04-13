import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Chargement
df = pd.read_csv("datasets/cereals.CSV")
df_clean = df[["Sugars", "Rating"]].dropna().copy()

X = df_clean["Sugars"].values
y = df_clean["Rating"].values

# ── Modèle 1 : RLS classique (référence) ─────────────────────
model_linear = smf.ols("Rating ~ Sugars", data=df_clean).fit()
r2_linear = model_linear.rsquared

# ── Modèle 2 : Log transformation (log de X) ─────────────────
# On ajoute 1 pour éviter log(0) si Sugars = 0
df_clean["log_Sugars"] = np.log(df_clean["Sugars"] + 1)
model_log = smf.ols("Rating ~ log_Sugars", data=df_clean).fit()
r2_log = model_log.rsquared

# ── Modèle 3 : Polynomial degré 2 ────────────────────────────
df_clean["Sugars2"] = df_clean["Sugars"] ** 2
model_poly2 = smf.ols("Rating ~ Sugars + Sugars2", data=df_clean).fit()
r2_poly2 = model_poly2.rsquared

# ── Modèle 4 : Polynomial degré 3 ────────────────────────────
df_clean["Sugars3"] = df_clean["Sugars"] ** 3
model_poly3 = smf.ols("Rating ~ Sugars + Sugars2 + Sugars3",
                       data=df_clean).fit()
r2_poly3 = model_poly3.rsquared

# ── Résumé des R² ─────────────────────────────────────────────
print("=" * 40)
print(f"  R² Linéaire         : {r2_linear:.4f}")
print(f"  R² Log(X)           : {r2_log:.4f}")
print(f"  R² Polynomial deg.2 : {r2_poly2:.4f}")
print(f"  R² Polynomial deg.3 : {r2_poly3:.4f}")
print("=" * 40)


X_range = pd.DataFrame({
    "Sugars":     np.linspace(X.min(), X.max(), 200),
    "log_Sugars": np.log(np.linspace(X.min(), X.max(), 200) + 1),
    "Sugars2":    np.linspace(X.min(), X.max(), 200) ** 2,
    "Sugars3":    np.linspace(X.min(), X.max(), 200) ** 3,
})

fig = plt.figure(figsize=(14, 10))
fig.suptitle("Comparaison des Transformations — Rating ~ Sugars",
             fontsize=14, fontweight="bold")

gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.3)

models = [
    (model_linear, "Linéaire",         r2_linear, "red",        "Sugars"),
    (model_log,    "Log(Sugars+1)",     r2_log,    "green",      "log_Sugars"),
    (model_poly2,  "Polynomial deg. 2", r2_poly2,  "purple",     "Sugars"),
    (model_poly3,  "Polynomial deg. 3", r2_poly3,  "darkorange", "Sugars"),
]

for i, (model, title, r2, color, xvar) in enumerate(models):
    ax = fig.add_subplot(gs[i // 2, i % 2])

    # Points
    ax.scatter(X, y, color="steelblue", alpha=0.5, s=30, label="Données")

    # Courbe ajustée
    y_pred = model.predict(X_range)
    ax.plot(X_range["Sugars"], y_pred,
            color=color, linewidth=2, label=f"R² = {r2:.4f}")

    ax.set_xlabel("Sugars (g)")
    ax.set_ylabel("Rating")
    ax.set_title(f"Modèle {title}", fontweight="bold")
    ax.legend(fontsize=9)

plt.savefig("transformations.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure sauvegardée : transformations.png")


# Bar chart comparatif des R²
fig2, ax = plt.subplots(figsize=(7, 4))

modeles = ["Linéaire", "Log(X+1)", "Polynomial\ndeg.2", "Polynomial\ndeg.3"]
r2_vals = [r2_linear, r2_log, r2_poly2, r2_poly3]
colors  = ["red", "green", "purple", "darkorange"]

bars = ax.bar(modeles, r2_vals, color=colors, alpha=0.75, edgecolor="black")

# Afficher les valeurs sur les barres
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.005,
            f"{val:.4f}", ha="center", fontsize=10, fontweight="bold")

ax.axhline(y=r2_linear, color="red", linestyle="--",
           linewidth=1, label=f"Référence linéaire ({r2_linear:.4f})")
ax.set_ylim(0, 1)
ax.set_ylabel("R²")
ax.set_title("Comparaison des R² selon la transformation",
             fontweight="bold")
ax.legend()

plt.tight_layout()
plt.savefig("r2_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure sauvegardée : r2_comparison.png")