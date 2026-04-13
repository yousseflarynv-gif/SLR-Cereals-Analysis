import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv("datasets/cereals.CSV")

print(df.head())
print(df.info())

df_clean = df[["Sugars", "Rating"]].copy()

df_clean = df_clean.dropna()

print(df_clean.shape)       
print(df_clean.describe())  

X = df_clean["Sugars"]
y = df_clean["Rating"]


slope, intercept, r, p_value, std_err = stats.linregress(X, y)

print(f"Intercept (b0): {intercept:.4f}")
print(f"Slope     (b1): {slope:.4f}")
print(f"r:              {r:.4f}")
print(f"p-value:        {p_value:.6f}")

model = smf.ols("Rating ~ Sugars", data=df_clean).fit()
print(model.summary())


plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="steelblue", alpha=0.6, label="Data points")


X_line = np.linspace(X.min(), X.max(), 100)
y_line = intercept + slope * X_line
plt.plot(X_line, y_line, color="red", linewidth=2, label="Regression line")

plt.xlabel("Sugars")
plt.ylabel("Rating")
plt.title("Simple Linear Regression: Rating ~ Sugars")
plt.legend()
plt.tight_layout()
plt.show()


print("=== Model Evaluation ===")
print(f"R²      : {model.rsquared:.4f}")
print(f"R² adj  : {model.rsquared_adj:.4f}")
print(f"r       : {r:.4f}")
print(f"p-value : {p_value:.6f}")
print()


anova_table = sm.stats.anova_lm(model, typ=1)
print("=== ANOVA Table ===")
print(anova_table)



residuals = model.resid

fig, ax = plt.subplots(figsize=(6, 5))
sm.qqplot(residuals, line="s", ax=ax)
ax.set_title("Q-Q Plot of Residuals")
plt.tight_layout()
plt.show()



# Get predictions with confidence intervals
X_pred = pd.DataFrame({"Sugars": np.linspace(X.min(), X.max(), 100)})
predictions = model.get_prediction(X_pred)
summary_frame = predictions.summary_frame(alpha=0.05)  # 95% CI

# Plot
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="steelblue", alpha=0.6, label="Data points")
plt.plot(X_pred["Sugars"], summary_frame["mean"], color="red", label="Regression line")
plt.fill_between(
    X_pred["Sugars"],
    summary_frame["mean_ci_lower"],
    summary_frame["mean_ci_upper"],
    color="red", alpha=0.2, label="95% Confidence Interval"
)

plt.xlabel("Sugars")
plt.ylabel("Rating")
plt.title("Regression Line with 95% Confidence Interval")
plt.legend()
plt.tight_layout()
plt.show()