# SLR Cereals Analysis

## Description
Simple Linear Regression analysis on the Cereals dataset.
Predicting cereal **Rating** based on **Sugar** content.

## Results
| Model        | R²     |
|--------------|--------|
| Linear       | 0.5835 |
| Log(X+1)     | 0.6487 |
| Polynomial 2 | 0.6292 |
| Polynomial 3 | 0.6300 |

## Files
- `slr_cereals.py` — Main SLR model
- `dashboard.py` — Visual dashboard
- `transformations.py` — R² improvements
- `report.tex` — LaTeX report

## Tech Stack
Python | Pandas | Statsmodels | Matplotlib | LaTeX