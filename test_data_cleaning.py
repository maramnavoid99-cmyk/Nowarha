
import pandas as pd
from src.data_cleaning import inspect_data

# Create a small dataset with intentional errors
test_data = {
    "house_id": [1, 2, 3, 4, 5, 5],
    "device": ["AC", "Fridge", "TV", "Fan", "Heater", "Heater"],
    "watt": [1200, 500, 200, 100, 2000, 2000],
    "hours_day": [8, 5, 3, 26, 2, 2],
    "kwh_month": [288, 75, 18, 78, -120, -120]
}

df_test = pd.DataFrame(test_data)

# Add missing and invalid values
df_test.loc[0, "hours_day"] = None

# Allow mixed data types in watt column
df_test["watt"] = df_test["watt"].astype("object")
df_test.loc[1, "watt"] = "invalid"

print("===== BEFORE CLEANING =====")
print(df_test)

print("\n===== CLEANING PROCESS =====")
cleaned_df = inspect_data(df_test)

print("\n===== AFTER CLEANING =====")
print(cleaned_df)

print("\n===== TEST RESULTS =====")
print("Original rows:", len(df_test))
print("Cleaned rows:", len(cleaned_df))
print("Missing values:", cleaned_df.isnull().sum().sum())
print("Duplicate rows:", cleaned_df.duplicated().sum())
print("Negative consumption:", (cleaned_df["kwh_month"] < 0).sum())
print(
    "Invalid hours:",
    ((cleaned_df["hours_day"] < 0) | (cleaned_df["hours_day"] > 24)).sum()
)

