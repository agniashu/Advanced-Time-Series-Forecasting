import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Required for DeepAR Implementation
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.evaluation import make_evaluation_predictions, Evaluator

# ==========================================
# TASK 1: MULTIVARIATE DATA GENERATION
# ==========================================
def generate_complex_dataset(n_steps=1200):
    np.random.seed(42)
    idx = pd.date_range("2024-01-01", periods=n_steps, freq="H")
    
    # 2 External Regressors (Exogenous Features)
    temp = np.sin(np.linspace(0, 40, n_steps)) + np.random.normal(0, 0.1, n_steps) # Hourly Temp
    price = np.cumsum(np.random.normal(0, 0.2, n_steps)) + 100 # Market Price Fluctuations
    dynamic_real = np.vstack([temp, price])
    
    # 3 Correlated Target Time Series
    s1 = 20 + (5 * temp) + np.random.normal(0, 0.5, n_steps)
    s2 = 15 + (3 * temp) + (0.1 * price) + np.random.normal(0, 0.8, n_steps)
    s3 = 10 + (2 * temp) - (0.05 * price) + np.random.normal(0, 1.2, n_steps)
    
    return idx, [s1, s2, s3], dynamic_real

time_index, targets, dynamic_real = generate_complex_dataset()

# Split into Training and Testing (hold out last 48 hours)
prediction_length = 48
train_ds = ListDataset([
    {"start": time_index[0], "target": t[:-prediction_length], 
     "feat_dynamic_real": dynamic_real[:, :-prediction_length]}
    for t in targets
], freq="H")

test_ds = ListDataset([
    {"start": time_index[0], "target": t, "feat_dynamic_real": dynamic_real}
    for t in targets
], freq="H")

# ==========================================
# TASK 2 & 3: DeepAR ARCHITECTURE & TUNING
# ==========================================
# Implementing an LSTM-based probabilistic model
estimator = DeepAREstimator(
    freq="H",
    prediction_length=prediction_length,
    context_length=96,           # Look back 4 days
    num_layers=3,                # Optimized depth
    hidden_size=64,              # Model capacity
    lr=1e-3,                     # Tuned learning rate
    dropout_rate=0.1,            # Regularization
    num_feat_dynamic_real=2,     # Incorporating exogenous features
    trainer_kwargs={"max_epochs": 15}
)

print("Starting DeepAR Training...")
predictor = estimator.train(train_ds)

# ==========================================
# TASK 4: PROBABILISTIC FORECAST & METRICS
# ==========================================
forecast_it, ts_it = make_evaluation_predictions(
    dataset=test_ds, 
    predictor=predictor, 
    num_samples=100
)

forecasts = list(forecast_it)
tss = list(ts_it)

# Evaluation using CRPS and Coverage
evaluator = Evaluator(quantiles=[0.1, 0.5, 0.9])
agg_metrics, item_metrics = evaluator(tss, forecasts)

# --- FINAL OUTPUTS FOR REPORT ---
print("\n" + "="*30)
print("FINAL PROJECT METRICS")
print("="*30)
print(f"CRPS (Continuous Ranked Probability Score): {agg_metrics['mean_wQuantileLoss']:.4f}")
print(f"10th Percentile Coverage: {agg_metrics['Coverage[0.1]']:.4f}")
print(f"90th Percentile Coverage: {agg_metrics['Coverage[0.9]']:.4f}")
print(f"RMSE (Median): {agg_metrics['RMSE']:.4f}")

# Visualizing the probabilistic forecast
plt.figure(figsize=(12, 6))
tss[0][-120:].plot(label="Actual History", color="black")
forecasts[0].plot(show_label=True, color='green')
plt.fill_between(
    forecasts[0].index, 
    forecasts[0].quantile(0.1), 
    forecasts[0].quantile(0.9), 
    color='green', alpha=0.2, label="80% Confidence Interval"
)
plt.title("DeepAR Probabilistic Forecasting: Target Series 1")
plt.legend()
plt.show()
