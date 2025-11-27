# src/optimizer.py

import numpy as np
from scipy.optimize import differential_evolution
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch

from .neural_network import EnergyNet, train_model

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ------------------------------------------------------
#   Evaluate a candidate solution (neurons, dropout, lr)
# ------------------------------------------------------
def _evaluate_candidate(candidate, X_tr, y_tr, X_val, y_val, input_dim):
    try:
        neurons = int(candidate[0])
        dropout = float(candidate[1])
        lr = 10 ** float(candidate[2])

        model = EnergyNet(input_dim, neurons=neurons, dropout=dropout)
        model = train_model(
            model,
            X_tr, y_tr,
            X_val, y_val,
            lr=lr,
            epochs=20
        )

        model.eval()
        with torch.no_grad():
            preds = model(torch.tensor(X_val, dtype=torch.float32)).numpy().flatten()

        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse

    except Exception as e:
        print("\n Candidate failed:", candidate, "Error:", e)
        return 1e6   # VERY LARGE penalty so DE ignores it


# ------------------------------------------------------
#   Differential Evolution Optimizer
# ------------------------------------------------------
def optimize_de(
    X_train,
    y_train,
    input_dim,
    popsize=6,
    maxiter=6,
    epochs_per_candidate=20,
    verbose=True
):
    """
    Runs Differential Evolution to optimize:
        neurons ∈ [16, 256]
        dropout ∈ [0.0, 0.5]
        log10(lr) ∈ [-5, -1]
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        shuffle=False,
        random_state=SEED
    )

    def objective(candidate):
        rmse = _evaluate_candidate(candidate, X_tr, y_tr, X_val, y_val, input_dim)
        if verbose:
            print(f"Candidate {candidate} -> RMSE {rmse:.5f}")
        return rmse

    bounds = [
        (16, 256),     # neurons
        (0.0, 0.5),    # dropout
        (-5.0, -1.0),  # log10(lr)
    ]

    result = differential_evolution(
        objective,
        bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=SEED,
        polish=True,
        disp=verbose
    )

    best = result.x
    best_params = {
        "neurons": int(best[0]),
        "dropout": float(best[1]),
        "lr": 10 ** float(best[2])
    }

    if verbose:
        print("\nDE Optimization Finished.")
        print("Best parameters:", best_params)

    return best_params, result
