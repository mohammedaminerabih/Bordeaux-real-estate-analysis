# Predicting price per m² in Bordeaux (DVF 2024 → 2025)

[![CI](https://github.com/mohammedaminerabih/Bordeaux-real-estate-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammedaminerabih/Bordeaux-real-estate-analysis/actions/workflows/ci.yml)

How well can the price per m² of a Bordeaux house or apartment be estimated from what a
listing shows? This project answers with France's public property-sales records (DVF):
models are developed on 2024 sales only, then tested once on 2025 sales.

## Results

**Test on 2025** (4,524 sales; every model trained on the 3,723 sales of 2024):

| Model | MAE (€/m²) | RMSE (€/m²) | R² |
|---|---:|---:|---:|
| Median baseline | 1,029.0 | 1,410.5 | −0.004 |
| Linear regression | 920.9 | 1,293.0 | 0.156 |
| **Random Forest (retained)** | **845.7** | **1,187.4** | **0.288** |
| Gradient Boosting | 862.3 | 1,207.6 | 0.264 |

The retained model's MAE is 18 % below the baseline; its 95 % bootstrap interval is
822–871 €/m². Gradient Boosting's interval (838–887) overlaps it: on 2025 alone the two are
close, and the choice rests on the 2024 cross-validation below.

**Model choice, on 2024 only:** 5-fold cross-validation where all the sales of a building stay
in the same fold. Random Forest: MAE 865.4 ± 49.9 €/m², R² 0.28 ± 0.03 (baseline 1,045.1 ±
72.4). It had the lowest mean MAE, so it was retained before 2025 was ever scored.

**Reading these numbers.** The model clearly beats a constant guess and holds up on a year it
has never seen, but it explains under a third of the price variation: the condition of the
home, its floor, view or energy rating are not in DVF. Errors pull towards the middle: the
cheapest fifth of homes is over-estimated by about 1,180 €/m² on average, the dearest fifth
under-estimated by about 1,410 €/m² ([`results/errors_by_price.csv`](results/errors_by_price.csv)).

## Method

1. **Data.** DVF geolocated files for Gironde, 2024 and 2025, filtered to the city of Bordeaux
   (INSEE code 33063). Checksums of the exact files: [`results/source_snapshot.md`](results/source_snapshot.md).
2. **One row per sale of one home.** DVF writes a sale on several rows, one for each property
   combined with each land use of its plot, every row repeating the full price. Rows that
   describe the same home and differ only by land use are one home; identical rows are several
   identical homes. Only ordinary sales ("Vente") of exactly one house or apartment are kept: for
   those, price per m² has a clear meaning. A sale whose rows disagree on the price stops the
   pipeline.
3. **Target.** `prix_m2` = sale price / built surface of the home.
4. **Outliers.** Prices outside 500–15,000 €/m², surfaces above 500 m², homes without rooms or
   coordinates are removed. These bounds were set before modelling.
5. **Features (8), all known when a home is listed.** Built surface, number of rooms, house or
   apartment, outbuilding sold with it (garage, parking space, cellar), land area, latitude,
   longitude, distance to the city centre. Each is computed from its own row, so nothing is
   learned across sales. The sale price and the deed date are never inputs.
6. **Evaluation.** Model choice by cross-validation on 2024, grouped by building; one final test
   on 2025. Permutation importance on 2025 shows what the model relies on: land area first, then
   distance to the centre and surface ([`results/permutation_importance.csv`](results/permutation_importance.csv)).

## What was found and fixed

| Problem | Effect | Fix |
|---|---|---|
| Sale price among the inputs (early version) | R² above 0.95, meaningless | Price removed from the inputs |
| Features from the deed date | Unknown when a home is listed | Removed |
| 38 engineered features (powers of the room count, latitude × rooms, constant coordinate bins) | Hard to justify, no gain | 7 simple features: lower MAE on 25 of 25 repeated folds, by 19.5 €/m² on average |
| Feature code copied in three scripts (about 1,500 lines) | One copy computed the distance to the centre with the wrong coordinate | A single `src/features.py` |
| A home repeated on one row per land use was summed | Houses of 200 m² counted as 400 m², at half their price per m² (3 kept sales of 2024) | Homes counted as rows ÷ land uses |
| Sales of several homes kept with a summed surface | Price per m² ill-defined for bulk sales | Only single-home sales kept |
| Random train/test split | 41 % of test sales had a training sale in the same building; error 617 €/m² on those vs 986 on the others, so scores were optimistic | Cross-validation grouped by building, final test on another year |
| Impurity-based feature importance | Biased towards continuous features | Permutation importance on the test year |

Adding the outbuilding flag and the land area was decided on 2024 only, with the grouped
cross-validation: MAE 886 → 865 €/m², R² 0.24 → 0.28.

**Sanity check of the target.** The 2024 median for apartments, 4,222 €/m², is close to the
figure the notaries published for older apartments in Bordeaux, as reported in the press (about
4,270 €/m², summer 2024). In 2025 the median is 4,120 €/m².

## Limitations

- Under a third of the variation is explained; the missing information (condition, floor, view,
  energy rating) is not in DVF.
- DVF also records sales at non-market prices (between relatives, partial shares); the 500 €/m²
  floor removes only the most extreme.
- A building is identified by its coordinates, which DVF gives for the plot: close but not exact.
- One city and two years. Prices in 2025 were close to 2024 (median 4,279 vs 4,353 €/m²); a
  year with a strong price change would need retraining.

## Run it

Python 3.14 (the versions in `requirements.txt` are the tested ones).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

python src/preprocessing.py   # downloads DVF 2024 and 2025 if needed, keeps Bordeaux
python src/data_cleaning.py   # one row per single-home sale + price per m²
python src/train.py           # cross-validation on 2024, test on 2025 -> results/
python src/error_analysis.py  # errors by price + residual plots -> results/

streamlit run app.py          # dashboard of the saved results (no data needed)
python -m pytest              # tests
ruff format --check . && ruff check .
```

The exploratory charts come from [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## Structure

```text
src/
  config.py          paths, years and settings shared by every script
  preprocessing.py   download and Bordeaux filter
  data_cleaning.py   one row per single-home sale, target, outliers
  features.py        the 8 model inputs and the building ids
  train.py           the 4 models, grouped cross-validation, test on 2025
  error_analysis.py  errors by price and residual plots
  dashboard_data.py  loads the saved results for the dashboard
app.py               Streamlit dashboard
tests/               cleaning, features, result files, dashboard
notebooks/           exploratory analysis of 2024
results/             tracked scores, importances, figures, data checksums
data/, models/       generated locally, not tracked
```

## Data source

[Demandes de valeurs foncières géolocalisées](https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees),
Etalab, published on data.gouv.fr under the Licence Ouverte.

## Author

Mohammed Amine Rabih · [portfolio](https://mohammedaminerabih.github.io/Portfolio/)
