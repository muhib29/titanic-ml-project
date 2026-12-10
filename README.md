# Titanic: Who Survived?

A beginner data analysis project on the Kaggle Titanic dataset (891 passengers), using Python, NumPy, pandas and Matplotlib.

**Question:** Which passengers were more likely to survive?

## What I did

- Cleaned missing data (`Age` filled with median, `Embarked` with mode, `Cabin` dropped)
- Compared survival rates by sex, passenger class and age group
- Plotted a 2x2 dashboard
- Built a simple rule-based predictor with NumPy
- Prepared features (`X`, `y`) for machine learning

## Results

| Group | Survival rate |
|---|---|
| Overall | 38.4% |
| Female | 74.2% |
| Male | 18.9% |
| 1st class | 63.0% |
| 2nd class | 47.3% |
| 3rd class | 24.2% |
| Child (age 13 and under) | 59.2% |

| Prediction rule | Accuracy |
|---|---|
| Female survives | 78.7% |
| Female or 1st class survives | 75.1% |

Adding the "1st class" condition lowered accuracy, because many first-class men did not survive. More rules do not always mean a better model.

*Accuracy is measured on `train.csv` itself.*

## How to run

1. Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data).
2. Open `Titanic_ML_Project.ipynb` in Google Colab and upload `train.csv`.
3. Select **Runtime → Run all**.

## Next step

Train a logistic regression model on the prepared features.
