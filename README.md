# Titanic: Who Survived?

A beginner data analysis project on the Kaggle Titanic dataset (891 passengers), using **Python**, **NumPy**, **pandas**, and **Matplotlib**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1T1v7DtsKkrOqi79RGD_kAsIKQkxNDNaB)

> **Question:** Which passengers were more likely to survive?

---

## What I Did

- Cleaned missing data (`Age` filled with median, `Embarked` with mode, `Cabin` dropped)
- Compared survival rates by sex, passenger class, and age group
- Plotted a 2×2 survival dashboard
- Built a simple rule-based predictor with NumPy
- Prepared features (`X`, `y`) for machine learning

---

## Dashboard

<img width="1011" height="811" alt="Titanic Survival Dashboard" src="https://github.com/user-attachments/assets/767ceb70-3969-45d1-a233-4927d1d95cf8" />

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

### Baseline Rule-Based Predictor

| Prediction Rule | Accuracy |
| :--- | :---: |
| Female survives | 78.7% |
| Female or 1st class survives | 75.1% |

Adding the `"1st class"` condition lowered accuracy because many first-class men did not survive. More rules do not always mean a better model.

*Accuracy is measured on `train.csv` itself.*

---

## How to Run

1. Open `Titanic_ML_Project.ipynb` in Google Colab (or clone this repository, which already includes `train.csv`).
2. Upload `train.csv` into your Colab session files if running directly from Colab.
3. Select **Runtime → Run all**.

---

## Next Step

Train a **Logistic Regression** model on the prepared `X` and `y` features.
