# Dataset Documentation

## Source
- **Dataset:** Seaborn Titanic dataset (`mwaskom/seaborn-data/titanic.csv`), identical to `seaborn.load_dataset("titanic")` used in the original [Titanic-Decision-Tree-Classification](https://github.com/aniket-844/Titanic-Decision-Tree-Classification) notebook.
- **File:** `data/titanic.csv` (891 rows × 15 columns)

## Preprocessing Used by the Model
Matching the original notebook pipeline:
1. Select the 5 relevant columns: `survived`, `pclass`, `sex`, `age`, `fare`.
2. Drop rows with missing values across those columns (`dropna`), which removes **177 rows** (all missing `age`) and leaves **714 complete-case rows**.
3. Encode `sex` as integer: `male -> 0`, `female -> 1`.
4. Cast `survived` and `pclass` to `int`.

## Summary Statistics (Cleaned n = 714)
- **Not Survived (`0`):** 424 passengers (59.38%)
- **Survived (`1`):** 290 passengers (40.62%)
- **Age range:** 0.42 – 80.0 years (median: 28.0)
- **Fare range:** £0.00 – £512.33 (median: £15.74)

> Note: `app.py` loads `data/titanic.csv` only for the **Dataset Insights** visualizations. If the file is missing, the app hides those charts rather than displaying fabricated statistics.
