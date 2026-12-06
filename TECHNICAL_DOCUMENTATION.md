 Technical Documentation
 Nowarha – Home Energy Intelligence System

 1. Project Overview

Nowarha is a Python-based home energy analysis system developed to understand household electricity consumption using the datasets available in the project.

The system processes and validates household energy records, analyzes consumption patterns across households and electrical devices, identifies statistically unusual consumption levels, generates energy-saving recommendations, and evaluates forecasting approaches.

It also integrates an SQLite database with an interactive Streamlit dashboard to store, retrieve, analyze, and visualize project data.

The project focuses on transforming energy consumption data into useful analytical insights that can support better understanding of household energy usage.

 2. Project Objectives

The main objectives of Nowarha are:

- Load and validate household electricity consumption data.
- Clean and prepare records for analysis.
- Calculate household and device consumption statistics.
- Compare consumption across households and electrical devices.
- Classify households into Low, Medium, and High consumption groups.
- Identify statistical outliers that may require further investigation.
- Generate device-specific energy-saving recommendations.
- Estimate potential energy savings through a hypothetical usage-reduction scenario.
- Experiment with machine learning and time-series forecasting approaches.
- Store and retrieve project data using SQLite and SQL.
- Present analytical results through an interactive dashboard.

 3. Dataset Description

The project uses the available household and device datasets.

 3.1 Current Household Dataset

The main dataset is:

`data/egypt_household_data.csv`

It contains household-level device consumption records.

The dataset includes:

| Column | Description |
|---|---|
| `house_id` | Unique household identifier |
| `device` | Electrical device name |
| `watt` | Device power rating in watts |
| `hours_day` | Average daily operating hours |
| `kwh_month` | Monthly electricity consumption in kWh |

The current dataset contains 10,000 records representing 1,000 households and 10 device categories.

 3.2 Device Summary Dataset

The file:

`data/devices_summary.csv`

contains device information, including device names and their approved power ratings.

It is used as a reference when checking device power values in the household dataset.

### 3.3 Historical Dataset

The historical dataset is:

`data/synthetic_monthly_history.csv`

It contains 120,000 synthetic records representing monthly consumption for 1,000 households and 10 device categories over 12 months, from December 2025 to November 2026.

**Important:** The historical records are synthetic data used for testing and evaluating forecasting methods. They are not actual electricity meter readings.

### 3.4 Monthly Consumption Calculation

The project uses the following relationship to calculate expected monthly electricity consumption:

\[
\text{Monthly kWh} =
\frac{\text{Watt} \times \text{Hours per Day} \times 30}{1000}
\]

The calculated value is compared with the recorded monthly consumption to identify possible differences.

4. Technologies and Libraries

| Technology | Actual Use |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, cleaning, transformation, and analysis |
| NumPy | Numerical calculations and data validation |
| Scikit-learn | Regression models, preprocessing, and forecasting experiments |
| Streamlit | Interactive dashboard development |
| Plotly Express | Interactive charts and visualizations |
| Plotly Graph Objects | Customized interactive charts |
| SQLite | Relational database storage |
| SQL | Data insertion, retrieval, aggregation, and database exploration |

The project also uses Python's built-in libraries, including `sqlite3`, `pathlib`, and other utilities for file handling and database management.

 5. Project Structure

The main project structure is organized as follows:

```text
Task.Nourha/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── devices_summary.csv
│   ├── egypt_household_data.csv
│   ├── synthetic_monthly_history.csv
│   └── nowarha.db
│
├── reports/
│   ├── device_forecast_2026_12.csv
│   ├── final_forecast_2026_12.csv
│   ├── household_forecast_2026_12.csv
│   ├── forecast_device_errors.csv
│   ├── forecast_model_comparison.csv
│   ├── forecast_recursive_model_comparison.csv
│   ├── forecast_recursive_test_results.csv
│   ├── forecast_test_results.csv
│   └── selected_forecast_model.csv
│
├── src/
│   ├── __init__.py
│   ├── analysis.py
│   ├── data_cleaning.py
│   ├── data_loader.py
│   ├── database.py
│   ├── database_queries.py
│   ├── forecasting.py
│   ├── historical_data.py
│   ├── prediction.py
│   └── recommendations.py
│
├── visualizations/
│   ├── charts.py
│   ├── abnormal_houses_comparison.png
│   ├── actual_vs_predicted.png
│   ├── average_device_consumption.png
│   └── top_10_houses.png
│
├── main.py
├── requirements.txt
│
└── test_*.py
```

The `data` directory contains the input datasets and SQLite database. The `src` directory contains the main processing, analysis, forecasting, recommendation, and database modules. The `dashboard` directory contains the Streamlit application, while `reports` stores generated forecasting outputs.

## 6. Data Loading and Cleaning

The data loading and cleaning components prepare the original datasets before they are used in the analytical workflow.

### 6.1 Data Loading — `data_loader.py`

This module handles loading the project's household and device datasets into Pandas DataFrames.

The loaded data is passed to the subsequent validation, cleaning, and analysis stages.

### 6.2 Data Cleaning — `data_cleaning.py`

The cleaning component inspects the input records and prepares the data for further processing.

The dashboard also uses the project's `inspect_data()` function to obtain the cleaned dataset for data-quality auditing and comparison.

Data validation considers relevant fields such as household identifiers, device names, power ratings, daily operating hours, and monthly consumption.

### 6.3 Data Quality Checks

The dashboard calculates and displays several data-quality indicators from the original dataset:

- Missing cells.
- Invalid numeric cells.
- Exact duplicate records.
- Duplicate household-device combinations.
- Invalid value rows.
- Zero operating-hour records.
- Unknown device names.
- Device power-rating mismatches.
- Differences between recorded and calculated monthly consumption.

These indicators help identify records and values that may require further review.

A zero operating-hour value is treated as a review indicator rather than automatically being considered an error.

The dashboard also compares the number of records loaded from SQLite with the number of records returned by the cleaning process. This is a record-count check, not a row-by-row comparison of all values.

## 7. Household and Device Analysis

### 7.1 Analysis Module — `analysis.py`

The analysis module validates the input DataFrame and performs household and device consumption analysis.

It checks required columns, numeric values, valid household identifiers, operating-hour ranges, nonnegative consumption, and duplicate household-device records.

### 7.2 Household Consumption Analysis

The module calculates:

- Total monthly consumption for each household.
- Average household consumption.
- Highest-consuming household.
- Lowest-consuming household.
- Top 10 households by monthly consumption.
- Daily household consumption statistics.

### 7.3 Device Consumption Analysis

The system calculates device-level consumption indicators, including:

- Total monthly consumption by device.
- Average monthly consumption by device.
- Percentage contribution of each device to total consumption.
- Average daily operating hours.
- Device consumption comparisons.

These results help identify which devices contribute most to household electricity usage.

### 7.4 Household Classification

Households are classified into three consumption levels:

- **Low:** Lower consumption group.
- **Medium:** Middle consumption group.
- **High:** Higher consumption group.

The classification uses consumption quantiles to divide the household distribution into approximate thirds when at least three households are available.

These are relative groups within the dataset, not fixed electricity-consumption thresholds.

### 7.5 Statistical Outlier Detection

The project uses the Interquartile Range (IQR) method to identify households with unusually high consumption values.

The upper outlier threshold is calculated as:

\[
\text{Upper Bound} = Q3 + 1.5 \times IQR
\]

Where:

\[
IQR = Q3 - Q1
\]

Households above the upper bound are identified for further review.

An IQR outlier is a statistical observation and does not automatically indicate an electrical fault or incorrect data.

### 7.6 High-Consumption Household Analysis

The analysis also examines the High consumption group by comparing:

- Average device consumption within the group.
- Overall average consumption for each device.
- Device contribution percentages within the group.
- Differences in daily operating hours.

This helps identify devices that contribute more significantly to consumption among high-consumption households.

## 8. Machine Learning Consumption Estimation

### Module: `prediction.py`

The project includes a Linear Regression model for estimating monthly electricity consumption using device-related features.

### 8.1 Input Features

The model uses:

- Device type.
- Device power multiplied by daily operating hours.

The engineered power-hours feature is:

\[
\text{Watt Hours} = \text{Watt} \times \text{Hours per Day}
\]

Device categories are transformed using One-Hot Encoding, while numerical features are passed to the regression model.

### 8.2 Model Training and Evaluation

The module:

1. Validates the input dataset.
2. Prepares numerical and categorical features.
3. Splits the records into training and testing sets using household-based grouping.
4. Trains a Linear Regression model.
5. Generates predictions for the test records.
6. Calculates regression evaluation metrics.

The household-based split is used to prevent records from the same household from appearing in both training and testing sets.

### 8.3 Evaluation Metrics

The model evaluation uses:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).

Important distinction: This Linear Regression component estimates monthly consumption from device information. It is separate from the historical time-series forecasting component described in the next section.

Because monthly consumption in the available dataset is calculated from device power and operating hours, the model learns a relationship already represented in the input data. Its evaluation should not be interpreted as proof of future forecasting performance or real-world generalization.

## 9. Historical Data and Forecasting

### 9.1 Historical Data — `historical_data.py`

The historical data component supports the preparation and validation of the monthly historical dataset used by the forecasting workflow.

The historical dataset contains synthetic monthly consumption records for households and devices.

### 9.2 Forecasting Module — `forecasting.py`

The forecasting module implements and evaluates two approaches:

1. Random Forest Regressor.
2. Last-Month Naive Forecast.

The purpose is to compare forecasting performance using the available historical data and generate predictions for a future month.

#9.3 Feature Engineering

The forecasting workflow creates time-series features for each household and device:

| Feature | Description |
|---|---|
| `lag_1` | Consumption in the previous month |
| `lag_2` | Consumption two months earlier |
| `rolling_mean_3` | Rolling average based on the previous three observations |
| `month_sin` | Sine transformation of the month |
| `month_cos` | Cosine transformation of the month |

The features are generated separately for each household-device sequence to preserve the time-series structure.

 9.4 Random Forest Model

The Random Forest model is implemented through a Scikit-learn pipeline.

The pipeline includes:

- One-Hot Encoding for device categories.
- Numerical forecasting features.
- A Random Forest Regressor.

The model is trained using historical records and evaluated on later months.

### 9.5 Last-Month Naive Forecast

The Last-Month Naive approach uses the previous month's consumption as the prediction for the next month.

For each household-device combination:

\[
\hat{y}_{t+1} = y_t
\]

Where:

- \(y_t\) represents the latest observed monthly consumption.
- \(\hat{y}_{t+1}\) represents the next month's prediction.

### 9.6 Forecast Evaluation

The forecasting module performs:

- One-step forecasting evaluation.
- Recursive multi-step forecasting evaluation.
- Comparison between Random Forest and Last-Month Naive.
- Device-level forecasting error analysis.
- Selection of a forecasting approach based on the one-step MAE comparison.

The evaluation metrics include:

- MAE.
- MSE.
- RMSE.
- R².

The recursive evaluation tests the forecasting approaches over multiple future steps, using generated predictions to update subsequent forecasting inputs.

### 9.7 Future Forecast Generation

After model evaluation, the selected forecasting approach is used to generate future consumption estimates for households and devices.

The workflow validates forecast records and checks household and device coverage before saving the results.

The generated reports include:

| Report | Purpose |
|---|---|
| `final_forecast_2026_12.csv` | Detailed future consumption predictions |
| `device_forecast_2026_12.csv` | Forecast totals by device |
| `household_forecast_2026_12.csv` | Forecast totals by household |
| `forecast_model_comparison.csv` | One-step model comparison |
| `forecast_test_results.csv` | Detailed one-step test predictions |
| `forecast_device_errors.csv` | Device-level error comparison |
| `forecast_recursive_model_comparison.csv` | Recursive evaluation comparison |
| `forecast_recursive_test_results.csv` | Detailed recursive evaluation results |
| `selected_forecast_model.csv` | Selected model and forecast summary |

The generated December 2026 forecast is based on the available synthetic historical dataset. It should be interpreted as an experimental forecast rather than a verified prediction of actual household electricity demand.

 10. Smart Recommendations and Energy Savings

 Module: `recommendations.py`

The recommendation component converts analysis results into device-specific energy-saving suggestions.

### 10.1 Recommendation Generation

Recommendations are generated using:

- Device contribution percentage.
- Difference between device consumption and the overall device average.
- Difference in daily operating hours.

Each device receives one of three priority levels:

- High.
- Medium.
- Low.

The priority rules use predefined contribution and operating-hour thresholds.

The recommendations are based on predefined rules and device-specific advice. They are not generated by an AI or machine learning recommendation model.

### 10.2 Potential Energy Savings Estimation

The project includes a function to estimate possible energy savings for high-consumption households.

The implemented scenario focuses on air-conditioner usage.

It assumes a reduction of up to one operating hour per day over 30 days, while ensuring that the estimated reduction does not exceed the device's actual operating hours or its recorded monthly consumption.

The estimated saving is calculated using:

\[
\text{Saving (kWh)} =
\frac{\text{Watt} \times \text{Reduced Hours per Day} \times 30}{1000}
\]

The result is aggregated across eligible air-conditioner records in the high-consumption group.

The saving percentage is calculated relative to the total consumption of the high-consumption households.

**Important:** This is a hypothetical calculation based on the stated assumptions. It does not represent measured or guaranteed real-world savings.

 11. SQLite Database Design

 11.1 Database Implementation — `database.py`

The project uses SQLite as its relational database.

The database is configured through:

`src/database.py`

The database path is defined by the project configuration as:

`data/nowarha.db`

The module provides:

- Database connection management.
- Database schema creation.
- Table initialization.
- Foreign-key enforcement.
- Transaction handling.
- Database integrity verification.

Database connections use Python's built-in `sqlite3` library.

### 11.2 Database Tables

The database contains six main tables.

| Table | Purpose |
|---|---|
| `devices` | Stores device names and approved power ratings |
| `households` | Stores household identifiers |
| `energy_records` | Stores current household-device consumption records |
| `historical_energy_records` | Stores historical monthly consumption records |
| `forecast_runs` | Stores forecasting run information and selected model details |
| `forecast_details` | Stores forecast results at overall, household, and device levels |

### 11.3 Table Relationships

The database uses primary keys and foreign keys to connect related records.

| Parent Table | Child Table | Relationship |
|---|---|---|
| `households` | `energy_records` | One-to-Many |
| `devices` | `energy_records` | One-to-Many |
| `households` | `historical_energy_records` | One-to-Many |
| `devices` | `historical_energy_records` | One-to-Many |
| `forecast_runs` | `forecast_details` | One-to-Many |
| `households` | `forecast_details` | Optional household reference |
| `devices` | `forecast_details` | Optional device reference |

 11.4 Database Constraints

The database schema includes:

- Primary key constraints.
- Foreign key constraints.
- Unique constraints.
- Check constraints.
- Default timestamp values.

Examples include:

- Device power must be greater than zero.
- Household identifiers must be positive.
- Daily operating hours must be between 0 and 24.
- Monthly consumption values must be nonnegative.
- A household-device combination must be unique in the current energy records.
- A household-device-month combination must be unique in historical records.
- Forecast detail levels must follow the defined overall, household, or device structure.

 11.5 Database Indexes

The schema defines indexes to support common lookups and joins.

| Index | Indexed Column |
|---|---|
| `idx_energy_house` | `energy_records.house_id` |
| `idx_energy_device` | `energy_records.device_id` |
| `idx_historical_month` | `historical_energy_records.forecast_month` |
| `idx_historical_house` | `historical_energy_records.house_id` |
| `idx_forecast_month` | `forecast_runs.forecast_month` |
| `idx_forecast_run` | `forecast_details.forecast_run_id` |

 11.6 Database Initialization and Verification

The database module provides functions to:

1. Open a database connection.
2. Create the required tables and indexes.
3. Initialize the database schema.
4. Verify the database structure.
5. Run SQLite's integrity check.

Table creation is handled with transaction commit and rollback behavior to help preserve database consistency if an SQLite error occurs.

 12. Database Queries and Data Integration

 Module: `database_queries.py`

This module connects the project's datasets to the SQLite database and provides SQL-based data retrieval functions.

 12.1 Data Preparation and Validation

The module prepares both current and historical datasets before loading them into SQLite.

Validation includes:

- Required column checks.
- Numeric conversion and validation.
- Device-name validation.
- Approved device power-rating checks.
- Operating-hour range checks.
- Nonnegative consumption checks.
- Duplicate household-device checks.
- Duplicate household-device-month checks for historical records.
- Historical date and monthly coverage checks.

The historical data preparation also checks that the historical source is identified as synthetic data.

 12.2 Loading Data into SQLite

The module provides functions to load:

- Device records.
- Household records.
- Current energy records.
- Historical energy records.

The loading workflow uses database transactions and commits successful operations or rolls back when an error occurs.

 12.3 SQL Query Functions

The module includes queries for retrieving:

- Consumption records for a selected household.
- Device consumption statistics.
- Monthly historical consumption totals.
- Database summary counts.

The queries use joins and aggregation to retrieve structured information from the related database tables.

 12.4 Dashboard Data Source

The dashboard uses SQLite as its canonical source for current and historical analytical data.

Current consumption is retrieved from `energy_records` through joins with `households` and `devices`.

Historical monthly consumption is aggregated from `historical_energy_records`.

The original CSV dataset is retained for data-quality auditing, while generated forecasting reports are read from the `reports` directory.

 13. Streamlit Interactive Dashboard

 Module: `dashboard/app.py`

The project includes an interactive dashboard developed using Streamlit, Pandas, NumPy, and Plotly.

The dashboard provides an interface for exploring household consumption, device analysis, forecasting results, recommendations, data quality, and database information.

 13.1 Project Integration

The dashboard integrates the following project modules:

- `data_loader.py`
- `data_cleaning.py`
- `analysis.py`
- `recommendations.py`
- `database.py`

It also reads the generated forecasting reports from the `reports` directory.

Database-backed data loading functions use Streamlit caching to reduce repeated data retrieval during application reruns.

 13.2 Dashboard Design

The interface includes:

- Custom black and gold visual theme.
- Arabic content and navigation.
- Sidebar navigation.
- Metric cards.
- Interactive Plotly charts.
- Data tables.
- Expandable sections.
- CSV download options.
- Responsive layout styling.

 13.3 Dashboard Sections

The dashboard contains seven main sections.

| Section | Description |
|---|---|
| Overview | Displays key project metrics, device averages, household classification, important insights, and top-consuming households |
| Device Intelligence | Compares device consumption, contribution percentages, and average daily operating hours |
| Household Insights | Displays household consumption distributions, classification groups, top-consuming households, and IQR outliers |
| Forecasting | Presents historical consumption, future forecasts, device and household predictions, and model evaluation results |
| Smart Recommendations | Displays device-specific recommendations, priority levels, and the estimated energy-saving scenario |
| Data Explorer | Allows users to inspect household records, data-quality indicators, cleaned data, device summaries, and database information |
| SQL Studio | Provides database table exploration, structure previews, predefined queries, and a read-only SQL editor |

13.4 Data Visualization

The dashboard uses Plotly Express and Plotly Graph Objects to present interactive visualizations, including:

- Bar charts for household and device consumption comparisons.
- Pie charts for device contribution and household classification.
- Histograms for household consumption distributions.
- Box plots for consumption variation.
- Line charts for historical and forecast consumption.
- Charts comparing forecasting model errors.

13.5 Forecasting Results Presentation

The Forecasting section reads the saved reports and displays:

- Selected forecasting model.
- Forecast month.
- Total predicted consumption.
- Average predicted consumption per household.
- Device-level forecasts.
- Household-level forecasts.
- One-step model comparison.
- Device-level forecasting errors.
- Recalculated MAE, RMSE, and R² from saved test predictions.

The dashboard also checks consistency between the detailed forecast, the selected-model summary, and the device and household forecast reports.

The dashboard presents one-step evaluation results. Recursive evaluation reports are generated by the forecasting workflow but are not displayed as a separate evaluation section in the current dashboard.

 13.6 SQL Studio

The SQL Studio provides a database exploration interface within the dashboard.

Its features include:

- Listing available database tables.
- Displaying record counts.
- Viewing table column names and data types.
- Previewing table records.
- Displaying the main database relationships.
- Providing predefined SQL examples.
- Running user-written SQL queries.
- Displaying query results.
- Downloading query results as CSV.

The query editor accepts `SELECT` and `WITH` queries and is designed for read-only database exploration.

The implementation enables SQLite's `PRAGMA query_only` mode during query execution and limits the displayed result set to 5,000 rows.

The SQL Studio is intended for database inspection and analysis, not for modifying project records.

 14. Generated Outputs and Reports

The project stores generated outputs in the `reports` and `visualizations` directories.

 14.1 Forecast Reports

The forecasting workflow generates CSV reports containing:

- Detailed future predictions.
- Device-level forecast totals.
- Household-level forecast totals.
- Model comparison metrics.
- Detailed test predictions.
- Device-level error comparisons.
- Recursive evaluation results.
- Selected model information.

These files are used by the dashboard to present forecasting results.

 14.2 Visualizations

The `visualizations` directory contains chart-related project files and generated image outputs, including:

- Average device consumption.
- Top 10 household consumption.
- Abnormal household comparisons.
- Actual versus predicted values.

15. Limitations and Considerations

The following points should be considered when interpreting the project's results:

1. **Synthetic historical data:** Historical records are generated for project experimentation and are not actual electricity meter readings.

2. **Consumption estimation:** The current monthly consumption dataset is based on device power and daily operating hours.

3. **Machine learning estimation:** The Linear Regression model estimates monthly consumption from device-related features. It is not the same as the historical forecasting model.

4. **Forecasting limitations:** Forecasting performance on synthetic historical data does not guarantee similar performance on real household electricity data.

5. **Statistical outliers:** IQR identifies unusual consumption values for review; it does not independently confirm electrical faults.

6. **Relative household classification:** Low, Medium, and High groups are determined from the distribution of the available households, rather than fixed consumption thresholds.

7. **Rule-based recommendations:** Recommendations are generated through predefined rules and thresholds, not through a trained recommendation model.

8. **Estimated savings:** The air-conditioner reduction scenario is hypothetical and should not be interpreted as guaranteed savings.

9. **Database and dashboard consistency:** The dashboard checks record counts between the cleaned CSV output and the SQLite dataset. This does not establish that every record is identical.

 16. Conclusion

Nowarha brings together data loading, cleaning, household and device analysis, statistical outlier detection, consumption estimation, forecasting experiments, energy-saving recommendations, and SQLite database integration.

The Streamlit dashboard provides a unified interface for exploring the results and understanding the underlying data.

By combining Python-based analysis, SQL data management, and interactive visualization, the project demonstrates a practical workflow for analyzing household electricity consumption and presenting data-driven insights.

---

Project: Nowarha – Home Energy Intelligence System  
Department: Software Development & Research and Development  
Main Language: Python  
Database: SQLite  
Query Language: SQL
Dashboard: Streamlit


