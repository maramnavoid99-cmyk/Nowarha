
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

CHART_STYLE = "whitegrid"
DPI = 300


# ==========================================
# 1. SAVE AND CLOSE CHART
# ==========================================

def save_chart(output_dir, filename):

    output_path = output_dir / filename

    try:
        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight"
        )

        print(f"Chart saved successfully: {filename}")

    except Exception as error:

        print(
            f"Error saving chart {filename}: {error}"
        )

    finally:

        plt.close()


# ==========================================
# 2. VALIDATE NUMERICAL SERIES
# ==========================================

def prepare_numeric_series(series, name):

    if not isinstance(series, pd.Series):

        print(
            f"Skipping {name}: expected a pandas Series."
        )

        return None

    result = pd.to_numeric(
        series,
        errors="coerce"
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if result.empty:

        print(
            f"Skipping {name}: no valid numerical data."
        )

        return None

    return result


# ==========================================
# 3. CREATE VISUALIZATIONS
# ==========================================

def create_charts(df, analysis_results, prediction_results):

    if not isinstance(analysis_results, dict):

        raise TypeError(
            "analysis_results must be a dictionary."
        )

    project_dir = Path(__file__).resolve().parent.parent

    output_dir = project_dir / "visualizations"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== CREATING VISUALIZATIONS =====")

    sns.set_theme(style=CHART_STYLE)

    created_charts = 0

    # ==========================================
    # CHART 1: AVERAGE DEVICE CONSUMPTION
    # ==========================================

    device_average = analysis_results.get(
        "device_average"
    )

    if device_average is not None:

        device_average = prepare_numeric_series(
            device_average,
            "device consumption chart"
        )

        if device_average is not None:

            device_average = device_average.sort_values(
                ascending=False
            )

            fig, ax = plt.subplots(
                figsize=(12, 7)
            )

            sns.barplot(
                x=device_average.index.astype(str),
                y=device_average.values,
                color="steelblue",
                ax=ax
            )

            ax.set_title(
                "Average Monthly Electricity Consumption by Device",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.set_xlabel(
                "Device",
                fontsize=11
            )

            ax.set_ylabel(
                "Average Consumption (kWh/month)",
                fontsize=11
            )

            ax.tick_params(
                axis="x",
                rotation=35
            )

            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")

            for container in ax.containers:

                ax.bar_label(
                    container,
                    fmt="%.1f",
                    padding=3,
                    fontsize=9
                )

            save_chart(
                output_dir,
                "average_device_consumption.png"
            )

            created_charts += 1

    else:

        print(
            "Skipping device consumption chart: no data."
        )

    # ==========================================
    # CHART 2: TOP 10 HOUSES
    # ==========================================

    top_10_houses = analysis_results.get(
        "top_10_houses"
    )

    if top_10_houses is not None:

        top_10_houses = prepare_numeric_series(
            top_10_houses,
            "top 10 houses chart"
        )

        if top_10_houses is not None:

            top_10_houses = (
                top_10_houses
                .sort_values(ascending=False)
                .head(10)
            )

            fig, ax = plt.subplots(
                figsize=(12, 7)
            )

            sns.barplot(
                x=top_10_houses.index.astype(str),
                y=top_10_houses.values,
                color="darkorange",
                ax=ax
            )

            ax.set_title(
                "Top 10 Houses by Monthly Electricity Consumption",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.set_xlabel(
                "House ID",
                fontsize=11
            )

            ax.set_ylabel(
                "Total Consumption (kWh/month)",
                fontsize=11
            )

            ax.tick_params(
                axis="x",
                rotation=35
            )

            for container in ax.containers:

                ax.bar_label(
                    container,
                    fmt="%.1f",
                    padding=3,
                    fontsize=9
                )

            save_chart(
                output_dir,
                "top_10_houses.png"
            )

            created_charts += 1

    else:

        print(
            "Skipping top houses chart: no data."
        )

    # ==========================================
    # CHART 3: IQR OUTLIER HOUSEHOLDS
    # ==========================================

    abnormal_data = analysis_results.get(
        "abnormal_comparison_df"
    )

    required_columns = [
        "device",
        "house_id",
        "kwh_month"
    ]

    if (
        isinstance(abnormal_data, pd.DataFrame)
        and not abnormal_data.empty
        and all(
            column in abnormal_data.columns
            for column in required_columns
        )
    ):

        abnormal_data = abnormal_data[
            required_columns
        ].copy()

        abnormal_data["device"] = (
            abnormal_data["device"]
            .astype("string")
            .str.strip()
        )

        abnormal_data["kwh_month"] = pd.to_numeric(
            abnormal_data["kwh_month"],
            errors="coerce"
        )

        abnormal_data["house_id"] = pd.to_numeric(
            abnormal_data["house_id"],
            errors="coerce"
        )

        abnormal_data = abnormal_data.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna(
            subset=required_columns
        )

        abnormal_data = abnormal_data[
            (abnormal_data["device"] != "")
            & (abnormal_data["house_id"] > 0)
            & (abnormal_data["kwh_month"] >= 0)
        ]

        duplicate_records = abnormal_data.duplicated(
            subset=["house_id", "device"],
            keep=False
        )

        if duplicate_records.any():

            print(
                "Skipping outlier chart: "
                "duplicate household-device records found."
            )

        elif abnormal_data.empty:

            print(
                "Skipping outlier chart: "
                "no valid outlier records."
            )

        else:

            abnormal_data["house_id"] = (
                abnormal_data["house_id"]
                .astype(int)
                .astype(str)
            )

            house_order = sorted(
                abnormal_data["house_id"].unique(),
                key=lambda value: int(value)
            )

            device_order = (
                abnormal_data.groupby("device")["kwh_month"]
                .mean()
                .sort_values(ascending=False)
                .index
                .tolist()
            )

            fig, ax = plt.subplots(
                figsize=(14, 7)
            )

            sns.barplot(
                data=abnormal_data,
                x="device",
                y="kwh_month",
                hue="house_id",
                hue_order=house_order,
                order=device_order,
                errorbar=None,
                ax=ax
            )

            ax.set_title(
                "Device Consumption in IQR Outlier Households",
                fontsize=15,
                fontweight="bold",
                pad=15
            )

            ax.set_xlabel(
                "Device",
                fontsize=11
            )

            ax.set_ylabel(
                "Monthly Consumption (kWh/month)",
                fontsize=11
            )

            ax.tick_params(
                axis="x",
                rotation=35
            )

            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")

            ax.legend(
                title="House ID",
                bbox_to_anchor=(1.02, 1),
                loc="upper left"
            )

            save_chart(
                output_dir,
                "abnormal_houses_comparison.png"
            )

            created_charts += 1

    else:

        print(
            "Skipping outlier chart: "
            "missing or invalid input data."
        )

    # ==========================================
    # CHART 4: CALCULATED VS PREDICTED DENSITY
    # ==========================================

    if (
        isinstance(prediction_results, dict)
        and "y_test" in prediction_results
        and "predictions" in prediction_results
    ):

        actual_values = pd.to_numeric(
            pd.Series(
                np.asarray(
                    prediction_results["y_test"]
                ).flatten()
            ),
            errors="coerce"
        )

        predicted_values = pd.to_numeric(
            pd.Series(
                np.asarray(
                    prediction_results["predictions"]
                ).flatten()
            ),
            errors="coerce"
        )

        if len(actual_values) != len(predicted_values):

            print(
                "Skipping prediction chart: "
                "actual and predicted lengths do not match."
            )

        elif len(actual_values) == 0:

            print(
                "Skipping prediction chart: no prediction data."
            )

        else:

            plot_data = pd.DataFrame({
                "Actual": actual_values,
                "Predicted": predicted_values
            })

            plot_data = plot_data.replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if plot_data.empty:

                print(
                    "Skipping prediction chart: "
                    "no valid numerical values."
                )

            else:

                min_value = min(
                    plot_data["Actual"].min(),
                    plot_data["Predicted"].min()
                )

                max_value = max(
                    plot_data["Actual"].max(),
                    plot_data["Predicted"].max()
                )

                if min_value == max_value:

                    min_value -= 1
                    max_value += 1

                # ----------------------------------
                # CREATE DENSITY PLOT
                # ----------------------------------

                fig, ax = plt.subplots(
                    figsize=(10, 8)
                )

                density = ax.hexbin(
                    plot_data["Actual"],
                    plot_data["Predicted"],
                    gridsize=45,
                    cmap="Blues",
                    mincnt=1,
                    bins="log",
                    linewidths=0.2
                )

                # Perfect prediction reference line
                ax.plot(
                    [min_value, max_value],
                    [min_value, max_value],
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label="Perfect Prediction"
                )

                colorbar = fig.colorbar(
                    density,
                    ax=ax
                )

                colorbar.set_label(
                    "Number of Predictions (log scale)",
                    fontsize=10
                )

                ax.set_title(
                    "Calculated vs Predicted Consumption",
                    fontsize=15,
                    fontweight="bold",
                    pad=15
                )

                ax.set_xlabel(
                    "Actual Consumption (kWh/month)",
                    fontsize=11
                )

                ax.set_ylabel(
                    "Predicted Consumption (kWh/month)",
                    fontsize=11
                )

                ax.set_xlim(
                    min_value,
                    max_value
                )

                ax.set_ylim(
                    min_value,
                    max_value
                )

                ax.set_aspect(
                    "equal",
                    adjustable="box"
                )

                ax.legend()

                ax.grid(
                    alpha=0.2
                )

                # ----------------------------------
                # DISPLAY MODEL METRICS
                # ----------------------------------

                mae = prediction_results.get("mae")
                rmse = prediction_results.get("rmse")
                r2 = prediction_results.get("r2")

                metrics = {
                    "MAE": mae,
                    "RMSE": rmse,
                    "R²": r2
                }

                metric_lines = []

                for metric_name, metric_value in metrics.items():

                    try:

                        metric_value = float(metric_value)

                        if np.isfinite(metric_value):

                            metric_lines.append(
                                f"{metric_name}: {metric_value:.4f}"
                            )

                        else:

                            metric_lines.append(
                                f"{metric_name}: N/A"
                            )

                    except (TypeError, ValueError):

                        metric_lines.append(
                            f"{metric_name}: N/A"
                        )

                ax.text(
                    0.04,
                    0.96,
                    "\n".join(metric_lines),
                    transform=ax.transAxes,
                    fontsize=10,
                    verticalalignment="top",
                    bbox={
                        "boxstyle": "round,pad=0.5",
                        "facecolor": "white",
                        "alpha": 0.85
                    }
                )

                # Methodological clarification
                fig.text(
                    0.5,
                    0.015,
                    "Note: This model learns the existing mathematical "
                    "relationship in the dataset. It does not demonstrate "
                    "future forecasting performance.",
                    ha="center",
                    fontsize=9,
                    wrap=True
                )

                save_chart(
                    output_dir,
                    "actual_vs_predicted.png"
                )

                created_charts += 1

    else:

        print(
            "Skipping prediction chart: "
            "prediction results are unavailable."
        )

    # ==========================================
    # 5. FINAL SUMMARY
    # ==========================================

    print("\n===== VISUALIZATION SUMMARY =====")

    print(
        f"Charts created successfully: {created_charts}"
    )

    print(
        f"Charts saved in: {output_dir}"
    )

    print(
        "\nVisualization process completed!"
    )
