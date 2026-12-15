# Titanic: Who Survived?

A beginner data analysis and machine learning project on the Kaggle Titanic dataset (891 passengers), using **Python**, **NumPy**, **pandas**, **Matplotlib** and **scikit-learn**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1T1v7DtsKkrOqi79RGD_kAsIKQkxNDNaB)

> **Question:** Which passengers were more likely to survive, and can a model predict it?

---

## What I Did

- Cleaned missing data (`Age` filled with median, `Embarked` with mode, `Cabin` dropped)
- Compared survival rates by sex, passenger class, and age group
- Plotted a 2×2 survival dashboard
- Built a simple rule-based predictor with NumPy
- Prepared features (`X`, `y`) and split them 80/20 into train and validation sets
- Trained and compared Logistic Regression, Decision Tree, Random Forest and KNN (with and without scaling)
- Checked train vs validation accuracy to spot overfitting

---

## Dashboard

<p align="center">
  <img src="titanic_dashboard.png" alt="Titanic Survival Dashboard" width="850" />
</p>

---

## Results

### Survival Rates by Group

| Group | Survival Rate |
| :--- | :---: |
| Overall | 38.4% |
| Female | 74.2% |
| Male | 18.9% |
| 1st class | 63.0% |
| 2nd class | 47.3% |
| 3rd class | 24.2% |
| Child (age 13 and under) | 59.2% |

### Rule-Based Predictor

| Prediction Rule | Accuracy |
| :--- | :---: |
| Female survives | 78.7% |
| Female or 1st class survives | 75.1% |

Adding the `"1st class"` condition lowered accuracy because many first-class men did not survive. More rules do not always mean a better model.

*These two accuracies are measured on all of `train.csv`.*

### Machine Learning Models

Models are compared on a held-out validation set (20% of the data, 179 passengers). 1 passenger is about 0.56 percentage points.

<p align="center">
  <img src="model_comparison.png" alt="Model comparison: train vs validation accuracy" width="850" />
</p>

| Model | Train accuracy | Validation accuracy | Gap (train − val) |
| :--- | :---: | :---: | :---: |
| 🥇 **Random Forest** | 98.5% | **81.6%** | 16.9 pp |
| Baseline (female rule) | – | 77.7% | – |
| Logistic Regression | 80.2% | 77.1% | 3.1 pp |
| Decision Tree | 98.5% | 77.1% | 21.4 pp |
| KNN (scaled) | 86.4% | 76.0% | 10.4 pp |
| KNN (unscaled) | 80.1% | 68.7% | 11.3 pp |

**Key takeaways**

- **Random Forest** was the best model (81.6%) and the only one clearly above the baseline (about +4 pp, or 7 passengers).
- The one-line **"female → survived"** baseline (77.7%) is essentially tied with Logistic Regression and Decision Tree (1 passenger difference) and beats both KNN models. `Sex` carries most of the signal.
- **Scaling** improved KNN from 68.7% to 76.0%, because `Fare` dominated the distance when unscaled.
- **Overfitting:** Decision Tree (gap 21.4 pp) and Random Forest (16.9 pp) memorize the training data. Logistic Regression has the smallest gap (3.1 pp).
- With only 179 validation rows, small differences between models are within noise.

---

## How to Run

1. Open `Titanic_ML_Project.ipynb` in Google Colab (or clone this repository, which already includes `train.csv`).
2. Upload `train.csv` into your Colab session files if running directly from Colab.
3. Select **Runtime → Run all**.

To run locally: `pip install numpy pandas matplotlib scikit-learn jupyter`

---

## Next Steps

- Use cross-validation for a more reliable model comparison
- Engineer new features (for example `FamilySize` and the title from `Name`)
- Tune Random Forest hyperparameters to reduce overfitting
