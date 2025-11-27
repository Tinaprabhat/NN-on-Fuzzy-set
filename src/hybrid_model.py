# src/hybrid_model.py

import numpy as np
import pandas as pd
import joblib
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .preprocessing import (
    load_data,
    clean_and_interpolate,
    add_time_features,
    scale_features,
    train_test_split,
)

from .fuzzy_system import FuzzyLoadForecaster
from .optimizer import optimize_de
from .neural_network import EnergyNet, train_model


# -------------------------------------------------------
#   MAKE FUZZY FEATURES
# -------------------------------------------------------
def make_fuzzy_features(df_scaled):
    """
    df_scaled: normalized dataframe with columns:
       ['AEP_MW', 'hour', 'day', 'month', 'day_of_week', 'is_weekend']
    Returns numpy arrays X, y
    """
    fuzzy = FuzzyLoadForecaster()
    rows = []
    targets = []

    prev_load = None

    for idx, row in df_scaled.iterrows():
        load = float(row["AEP_MW"])
        hour = int(row["hour"])
        day = int(row["day_of_week"])
        month = int(row["month"])

        degrees = fuzzy.fuzzify(hour, day, month, load)

        if prev_load is None:
            prev_load = load
            continue

        base_feats = [
            load, prev_load,
            hour,
            day,
            month,
            row["is_weekend"]
        ]

        fuzzy_feats = [
            degrees["load_low"],
            degrees["load_medium"],
            degrees["load_high"],
            degrees["hour_morning"],
            degrees["hour_afternoon"],
            degrees["hour_night"],
            degrees["weekday"],
            degrees["weekend"],
            degrees["summer"],
            degrees["winter"],
            degrees["neutral"],
        ]

        rows.append(base_feats + fuzzy_feats)
        targets.append(load)

        prev_load = load

    X = np.array(rows, dtype=float)
    y = np.array(targets, dtype=float)
    return X, y


# -------------------------------------------------------
#   MODEL EVALUATION
# -------------------------------------------------------
# near top of file (ensure numpy is imported)
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_model(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy().flatten()

    rmse = np.sqrt(mean_squared_error(y, preds))   # <-- changed
    mae = mean_absolute_error(y, preds)
    mape = np.mean(np.abs((y - preds) / np.where(y == 0, 1e-8, y))) * 100

    return {"rmse": rmse, "mae": mae, "mape": mape}, preds

# -------------------------------------------------------
#   FULL PIPELINE
# -------------------------------------------------------
def run_pipeline(
    data_path="data/AEP_hourly.csv",
    save_prefix="models/energy_hybrid"
):

    print(" Loading & preprocessing data...")
    df = load_data(data_path)
    df = clean_and_interpolate(df)
    df = add_time_features(df)
    df_scaled, scaler = scale_features(df)
    train_df, test_df = train_test_split(df_scaled)

    print(" Creating fuzzy-enhanced features...")
    X_train, y_train = make_fuzzy_features(train_df)
    X_test, y_test = make_fuzzy_features(test_df)
    input_dim = X_train.shape[1]

    print(" Starting Differential Evolution optimization...")
    best_params, de_result = optimize_de(
        X_train,
        y_train,
        input_dim,
        popsize=6,
        maxiter=6,
        epochs_per_candidate=20,
        verbose=True
    )

    print("\n Best Hyperparameters Found:", best_params)

    print("\nTraining final PyTorch model...")
    model = EnergyNet(
        input_dim,
        neurons=best_params["neurons"],
        dropout=best_params["dropout"],
    )

    model = train_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        lr=best_params["lr"],
        epochs=100
    )

    print("Evaluating model...")
    train_metrics, train_preds = evaluate_model(model, X_train, y_train)
    test_metrics, test_preds = evaluate_model(model, X_test, y_test)

    print("\nTRAIN METRICS:", train_metrics)
    print(" TEST METRICS:", test_metrics)

    print("\n Saving model & scaler...")
    torch.save(model.state_dict(), f"{save_prefix}_pytorch.pth")
    joblib.dump(scaler, f"{save_prefix}_scaler.pkl")
    joblib.dump(best_params, f"{save_prefix}_params.pkl")

    print("All saved!")

    return {
        "model": model,
        "scaler": scaler,
        "best_params": best_params,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics
    }

