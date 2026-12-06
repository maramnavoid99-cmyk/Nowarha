
from src.data_loader import load_data
from src.data_cleaning import inspect_data
from src.analysis import analyze_households
from src.recommendations import (
    generate_recommendations,
    estimate_energy_savings
)
from src.prediction import train_prediction_model
from visualizations.charts import create_charts


def main():

    print("===== NOWARHA PROJECT =====")
    print("Home Energy Consumption Analysis System")

    # 1. Load datasets
    df, summary = load_data()

    print("\n===== DEVICE SUMMARY DATA =====")
    print(summary.to_string(index=False))

    # 2. Inspect and validate data
    df = inspect_data(df)

    # 3. Analyze household and device consumption
    analysis_results = analyze_households(df)

    # 4. Generate energy-saving recommendations
    recommendations_df = generate_recommendations(
        analysis_results
    )

    # 5. Estimate possible energy savings
    savings_results = estimate_energy_savings(
        analysis_results["high_houses_data"]
    )

    # 6. Train and evaluate the consumption estimation model
    prediction_results = train_prediction_model(df)

    # 7. Generate visualizations
    create_charts(
        df,
        analysis_results,
        prediction_results
    )

    print("\n===== NOWARHA PROJECT COMPLETED =====")

    return {
        "data": df,
        "summary": summary,
        "analysis": analysis_results,
        "recommendations": recommendations_df,
        "savings": savings_results,
        "prediction": prediction_results
    }


if __name__ == "__main__":
    results = main()




