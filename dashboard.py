import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ── Load & Clean ──────────────────────────────────────────────
df = pd.read_csv("datasets/cereals.CSV")
df_clean = df[["Sugars", "Rating"]].dropna().copy()

X = df_clean["Sugars"]
y = df_clean["Rating"]

slope, intercept, r, p_value, std_err = stats.linregress(X, y)
model = smf.ols("Rating ~ Sugars", data=df_clean).fit()
residuals = model.resid

X_pred = pd.DataFrame({"Sugars": np.linspace(X.min(), X.max(), 100)})
predictions = model.get_prediction(X_pred)
summary_frame = predictions.summary_frame(alpha=0.05)

# ── Dashboard Layout: 2x2 grid ────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle("SLR Analysis — Cereals Dataset\nRating ~ Sugars",
             fontsize=15, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# ── Plot 1: Regression + CI band ─────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(X, y, color="steelblue", alpha=0.6, s=40, label="Data points")
ax1.plot(X_pred["Sugars"], summary_frame["mean"],
         color="red", linewidth=2, label="Regression line")
ax1.fill_between(X_pred["Sugars"],
                 summary_frame["mean_ci_lower"],
                 summary_frame["mean_ci_upper"],
                 color="red", alpha=0.15, label="95% CI")
ax1.set_xlabel("Sugars (g)")
ax1.set_ylabel("Rating")
ax1.set_title("Regression Line + 95% CI")
ax1.legend(fontsize=8)

# ── Plot 2: Q-Q Plot ──────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
sm.qqplot(residuals, line="s", ax=ax2, alpha=0.6)
ax2.set_title("Q-Q Plot of Residuals")

# ── Plot 3: Residuals vs Fitted ───────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
fitted = model.fittedvalues
ax3.scatter(fitted, residuals, color="darkorange", alpha=0.6, s=40)
ax3.axhline(0, color="red", linewidth=1.5, linestyle="--")
ax3.set_xlabel("Fitted Values")
ax3.set_ylabel("Residuals")
ax3.set_title("Residuals vs Fitted Values")

# ── Plot 4: Stats Table ───────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.axis("off")

anova = sm.stats.anova_lm(model, typ=1)
table_data = [
    ["Metric", "Value", "Interpretation"],
    ["R²",          f"{model.rsquared:.4f}",     "58% variance explained"],
    ["R² adjusted", f"{model.rsquared_adj:.4f}", "Corrected for sample size"],
    ["r (Pearson)", f"{r:.4f}",                  "Strong negative corr."],
    ["p-value",     f"{p_value:.2e}",             "Significant (< 0.05) ✓"],
    ["F-statistic", f"{model.fvalue:.2f}",    "Global model significance"],
    ["SS Model",    f"{anova['sum_sq'][0]:.2f}",  "Variance by Sugars"],
    ["SS Residual", f"{anova['sum_sq'][1]:.2f}",  "Unexplained variance"],
    ["Intercept",   f"{intercept:.4f}",           "Rating when Sugars=0"],
    ["Slope",       f"{slope:.4f}",               "Rating drop per sugar unit"],
]

tbl = ax4.table(cellText=table_data[1:],
                colLabels=table_data[0],
                cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.2, 1.5)

# Style header row
for j in range(3):
    tbl[0, j].set_facecolor("#2c3e50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

ax4.set_title("Model Statistics Summary", fontweight="bold", pad=12)

# ── Save & Show ───────────────────────────────────────────────
plt.savefig("slr_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard saved as slr_dashboard.png")