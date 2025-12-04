## 🏆 Kaggle Competition Acknowledgement

This project implements a solution for the Kaggle competition:  
**[Predict the Wind Speed at a Wind Turbine](https://www.kaggle.com/competitions/predict-the-wind-speed-at-a-wind-turbine)**

### About the Competition
- **Dataset**: Provided by the competition host on Kaggle
- **Objective**: Predict wind speed at wind turbine location
- **Resources**: Full competition details, evaluation criteria, and leaderboard available on the [official competition page](https://www.kaggle.com/competitions/predict-the-wind-speed-at-a-wind-turbine)

## 💻 Installation
Python version:
```
3.11 or versions that support the dependencies in the requirements.txt
```

Install dependencies:
```bash
pip install -r requirements.txt
```
Or quick installation via uv:
```bash
pip install uv
```
```bash
uv pip install -r requirements.txt
```
Notice: Jupyter not included in requirements.txt, please install if run any .ipynb files

## 🔍 File Introductions
| File | Description |
|----------|----------|
| analysis_features.ipynb | Preliminary analysis of the train dataset and its features |
| main.py | Main Python script to train model and predict test dataset |
| output.csv | Final output of the test prediction (**format requirements** in [sample_submission.csv](https://www.kaggle.com/competitions/predict-the-wind-speed-at-a-wind-turbine/data?select=sample_submission.csv)) |
| requirements.txt | Dependencies to be installed|


## 📈 Models
| Model | Preprocessing |Feature Engineering |Assumption |
|----------|----------|----------|----------|
| XGBoost_1 | Remove All Missing Values | Date Decomposition, Cyclical Feature Encoding |Independent Observations |
| XGBoost_2 | Remove All Missing Values |Date Decomposition, Cyclical Feature Encoding |Time Series|
| XGBoost_3 | Remove Target Missing Values |Date Decomposition, Cyclical Feature Encoding |Time Series|

## 📊 Performance
| Model | Private Score (MAE) | Public Score (MAE) |
|----------|----------|----------|
| XGBoost_1 | 0.30700 |0.30541 |
| **XGBoost_2** | **0.30368** |**0.30163** |
| XGBoost_2 | 0.30622 |0.30365 |

## 🎯 Model Hyperparameters
**XGBoost Model 2** - Optimized via [Bayesian Optimization/Optuna]
```python
params = {
    'n_estimators': 6581,
    'max_depth': 8,
    'learning_rate': 0.008252,
    'subsample': 0.5520,
    'colsample_bytree': 0.5108,
    'reg_alpha': 0.2582,
    'reg_lambda': 0.2552,
    'min_child_weight': 1,
    'gamma': 0.1943,
    'random_state': 42,
    'tree_method': 'hist',
    'device': 'cuda',
    'eval_metric': 'mae'
}
```
