from src.preprocessing import *

df = load_data("AEP_hourly.csv")
df = clean_and_interpolate(df)
df = add_time_features(df)
df_scaled, scaler = scale_features(df)
train, test = train_test_split(df_scaled)

print("Training samples:", len(train))
print("Testing samples:", len(test))
print(train.head())

from src.fuzzy_system import FuzzyLoadForecaster

fuzzy = FuzzyLoadForecaster()

test_hour = 18
test_day = 2
test_month = 7
test_load = 0.65  # normalized load

degrees = fuzzy.fuzzify(test_hour, test_day, test_month, test_load)

print("Fuzzification Output:")
for k, v in degrees.items():
    print(f"{k}: {round(v, 3)}")


# main.py
from src.hybrid_model import run_pipeline

if __name__ == "__main__":
    out = run_pipeline(data_path="AEP_hourly.csv", save_prefix="models/energy_hybrid")
    print("Pipeline finished. Test metrics:", out["test_metrics"])
