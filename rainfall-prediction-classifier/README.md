# Rainfall Prediction Classifier

IBM AI Engineering Professional Certificate — Course 1 (Machine Learning with Python) final project.

Predicts whether it will rain tomorrow (`RainTomorrow`) from historical Australian weather data (weatherAUS, 145,460 daily records).

## Approach
- **Preparation:** date parsing (month), engineered features (TempRange, HumidityChange, PressureChange), median/mode imputation, one-hot encoding, standard scaling — all inside a leakage-safe sklearn `Pipeline`.
- **Models compared:** Logistic Regression, Decision Tree, Random Forest (depth-capped after validation).
- **Evaluation:** accuracy, precision, recall (true positive rate), F1, ROC-AUC, confusion matrices, ROC curves, feature importance.

## Results (held-out test set, 20%)
| Model | Accuracy | True Positive Rate |
|---|---|---|
| Random Forest | 85.7% | 49% |
| Logistic Regression | 85.0% | 52% |

Random Forest is the better overall predictor (higher accuracy, precision, F1 and ROC-AUC); Logistic Regression catches slightly more rainy days at the cost of more false alarms. Most important feature: **Humidity3pm**.

## Files
- `Rainfall-Prediction-Classifier-Final-Project.ipynb` — executed notebook (outputs + charts included)
- `rainfall_classifier.joblib` — trained pipeline
- `weatherAUS.csv` — dataset (public Kaggle "Rain in Australia" data)
