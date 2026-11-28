# Titanic Survival Prediction Using Decision Tree Classification

## Project overview

This project builds and evaluates a scikit-learn **Decision Tree Classifier** to predict whether a passenger on the Titanic survived. It uses only the five requested Seaborn dataset columns, compares the classifier with a majority-class baseline, examines train/test accuracy as tree depth increases, and produces an executed Jupyter notebook, five PNG visualizations, and a CSV of actual evaluation results.

The final model is the specified `DecisionTreeClassifier(max_depth=4, random_state=42)`. Performance values in this report were inserted from the executed notebook's `results/evaluation_results.csv`; the notebook computes them from the downloaded dataset and test predictions rather than hardcoding them.

## Objectives

- Load and inspect the Seaborn Titanic dataset.
- Keep only `survived`, `pclass`, `sex`, `age`, and `fare`.
- Clean missing values and encode `sex` as `male = 0`, `female = 1`.
- Create a stratified 80/20 train/test split.
- Compare a training-set majority-class baseline with a depth-4 decision tree.
- Evaluate on held-out test observations with accuracy, confusion matrix, MSE, precision, recall, F1-score, and a classification report.
- Visualize class distribution, the confusion matrix, tree structure, depth comparison, and feature importance.
- Discuss overfitting, generalization, and the limitations of this analysis.

## Dataset description

The notebook loads the dataset with `sns.load_dataset('titanic')` and immediately selects the five columns required for this assignment. The source contains passenger-level records; the notebook reports its exact shape, types, missingness, and survival distribution during execution. The executed source contained **891** rows; complete-case cleaning removed **177** rows, leaving **714** observations.

The target is `survived`: `0` means the passenger did not survive and `1` means the passenger survived.

## Features and target

| Role | Column | Description |
|---|---|---|
| Feature | `pclass` | Passenger ticket class (1, 2, or 3) |
| Feature | `sex` | Encoded sex (`male = 0`, `female = 1`) |
| Feature | `age` | Passenger age in years |
| Feature | `fare` | Passenger fare |
| Target | `survived` | Survival label (`0` = no, `1` = yes) |

## Technologies used

- Python 3.10+
- Jupyter Notebook and IPython kernel
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Data preprocessing

1. Load with Seaborn and retain only the five assignment columns.
2. Drop rows with a missing value in any selected column (complete-case analysis; no imputation is performed).
3. Map `male` to `0` and `female` to `1`.
4. Verify the cleaned modeling data contains no missing values.
5. Use `pclass`, `sex`, `age`, and `fare` as features; use `survived` as the target.

This simple cleaning choice is transparent and meets the assignment requirements, but discarding incomplete records can reduce sample size and may introduce selection bias.

## Model training and data split

The notebook uses the required stratified split:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The majority-class baseline always predicts the most frequent label in `y_train`. The final decision tree is configured as `DecisionTreeClassifier(max_depth=4, random_state=42)` and is fitted only on `X_train` and `y_train`. Test observations are not used during `.fit()`.

## Evaluation metrics

All final classification metrics below were computed from the actual held-out `y_test` and the final tree's predictions. The notebook also prints the complete per-class classification report.

| Result | Executed value |
|---|---:|
| Cleaned observations | 714 |
| Training samples | 571 |
| Testing samples | 143 |
| Baseline majority class | Did not survive (0) |
| Baseline accuracy | 0.5944 |
| Final decision tree (`max_depth=4`) training accuracy | 0.8476 |
| Final decision tree test accuracy | 0.7972 |
| Mean squared error (test) | 0.2028 |
| Precision for `survived = 1` | 0.7636 |
| Recall for `survived = 1` | 0.7241 |
| F1-score for `survived = 1` | 0.7434 |
| Beats majority-class baseline? | Yes |

The final decision tree's test accuracy is **0.7972**, compared with **0.5944** for the baseline. The tree outperforms the baseline by **+0.2028** accuracy points on this split.

### Confusion matrix

With labels ordered `[0, 1]`, rows are actual values and columns are predictions:

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **Actual 0** | TN = 72 | FP = 13 |
| **Actual 1** | FN = 16 | TP = 42 |

- **True Positive (TP):** actual survivor correctly predicted as a survivor.
- **True Negative (TN):** actual non-survivor correctly predicted as a non-survivor.
- **False Positive (FP):** actual non-survivor incorrectly predicted as a survivor.
- **False Negative (FN):** actual survivor incorrectly predicted as a non-survivor.

For this binary 0/1 target, mean squared error is the fraction of incorrect binary predictions (and therefore equals `1 - accuracy` for these labels).

## Overfitting analysis

The notebook fits separate trees at `max_depth` values 1 through 12 on the training partition and reports both training and testing accuracy. The executed values are shown here:

| Maximum depth | Training accuracy | Testing accuracy |
|---:|---:|---:|
| 1 | 0.7793 | 0.7832 |
| 2 | 0.7951 | 0.7762 |
| 3 | 0.8179 | 0.8112 |
| 4 | 0.8476 | 0.7972 |
| 5 | 0.8651 | 0.7622 |
| 6 | 0.8827 | 0.7832 |
| 7 | 0.9159 | 0.7832 |
| 8 | 0.9247 | 0.7902 |
| 9 | 0.9475 | 0.7692 |
| 10 | 0.9562 | 0.7622 |
| 11 | 0.9650 | 0.7692 |
| 12 | 0.9685 | 0.7762 |

In this run, the specified depth-4 model has training accuracy **0.8476** and test accuracy **0.7972**. At depth 12, training accuracy is **0.9685** while test accuracy is **0.7762**. This illustrates how a deeper tree can fit the training sample more closely without a corresponding improvement in generalization.

**Important:** the depth experiment is an educational comparison, not an unbiased model-selection procedure. Although the depth-4 final model was specified in advance and not chosen from the curve, the assignment requests test-set scores for all depths. A production workflow should tune depth with cross-validation or a validation set using only training data, and reserve the final test set for one-time evaluation.

## Feature importance

Feature importance is extracted from the final fitted tree's `feature_importances_` attribute and sorted in descending order:

| Feature | Impurity-based importance |
|---|---:|
| `sex` | 0.5451 |
| `pclass` | 0.2350 |
| `age` | 0.1376 |
| `fare` | 0.0824 |

The most important feature in this fitted model is **`sex`** (importance **0.5451**). These impurity-based scores summarize how this particular tree used the inputs; they do **not** establish causation or prove that a feature caused survival.

## Visualizations

All figures are generated by the executed notebook and saved in `outputs/`:

- `outputs/survival_distribution.png` — survival counts in the cleaned analysis sample.
- `outputs/confusion_matrix.png` — test-set confusion matrix heatmap.
- `outputs/decision_tree.png` — fitted depth-4 decision tree.
- `outputs/depth_accuracy_comparison.png` — training and testing accuracy for depths 1–12.
- `outputs/feature_importance.png` — final tree's feature importance.

![Survival distribution](outputs/survival_distribution.png)

![Confusion matrix](outputs/confusion_matrix.png)

![Decision tree](outputs/decision_tree.png)

![Training and testing accuracy by depth](outputs/depth_accuracy_comparison.png)

![Feature importance](outputs/feature_importance.png)

## Limitations

- Complete-case filtering drops rows with missing selected values (primarily age in this dataset) and may bias the retained sample.
- Only four features are used; the analysis does not include other available passenger attributes.
- Metrics come from one fixed random split and may vary under another split.
- The educational depth curve reports repeated test scores, so it should not be used to claim an unbiased optimal depth.
- Impurity-based feature importance is model-specific and is not causal evidence.
- Seaborn may need internet access on first run to download the Titanic dataset.

## Conclusion

The project provides a reproducible end-to-end Titanic survival classification workflow. On this executed run, the depth-4 decision tree outperformed the majority-class baseline on the stratified test split. Its results should be interpreted in light of the complete-case preprocessing, limited feature set, single split, and educational depth analysis.

## Installation

Use Python 3.10 or newer. From a terminal, change into the project directory, then install the listed packages:

```bash
cd Titanic-Decision-Tree-Classification
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The notebook obtains the dataset through Seaborn. Make sure the environment can access the internet on the first run (or has Seaborn's dataset cache available).

## How to open and run the notebook

From the project directory, launch Jupyter:

```bash
jupyter notebook Titanic_Decision_Tree.ipynb
```

Alternatively, launch JupyterLab:

```bash
jupyter lab
```

Open `Titanic_Decision_Tree.ipynb` and choose **Run → Run All Cells**. The notebook is already executed in the submitted project. Running it from the project folder regenerates the PNGs in `outputs/` and `results/evaluation_results.csv`.

## Project structure

```text
Titanic-Decision-Tree-Classification/
├── Titanic_Decision_Tree.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── outputs/
│   ├── survival_distribution.png
│   ├── confusion_matrix.png
│   ├── decision_tree.png
│   ├── depth_accuracy_comparison.png
│   └── feature_importance.png
└── results/
    └── evaluation_results.csv
```

## Upload to GitHub

1. Create a new empty repository on GitHub named `Titanic-Decision-Tree-Classification` (do not initialize it with a separate README or license).
2. In a terminal, change to this project folder and run:

```bash
git init
git add .
git commit -m "Add Titanic decision tree classification project"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/Titanic-Decision-Tree-Classification.git
git push -u origin main
```

Replace `<YOUR_USERNAME>` with your GitHub username. The repository URL after upload will be:

```text
https://github.com/<YOUR_USERNAME>/Titanic-Decision-Tree-Classification
```

Submit that public repository URL if your assignment requests a GitHub link. If a local upload is accepted instead, submit the project folder/archive provided by your course platform.
