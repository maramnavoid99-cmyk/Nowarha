
import unittest
import pandas as pd

from contextlib import redirect_stdout
from io import StringIO

from src.recommendations import (
    generate_recommendations,
    estimate_energy_savings
)


class TestRecommendations(unittest.TestCase):

    def make_analysis_results(self):
        high_device_analysis = pd.DataFrame(
            {
                "contribution_percentage": [25.0, 10.0, 3.0],
                "difference": [50.0, 10.0, 2.0]
            },
            index=["تكييف", "ثلاجة", "تلفزيون"]
        )

        usage_comparison = pd.DataFrame(
            {
                "hours_difference": [1.0, 0.2, 0.1]
            },
            index=["تكييف", "ثلاجة", "تلفزيون"]
        )

        return {
            "high_device_analysis": high_device_analysis,
            "usage_comparison": usage_comparison
        }

    def make_savings_data(self):
        return pd.DataFrame([
            {
                "house_id": 1,
                "device": "تكييف",
                "watt": 1000,
                "hours_day": 2,
                "kwh_month": 60
            },
            {
                "house_id": 1,
                "device": "تلفزيون",
                "watt": 200,
                "hours_day": 5,
                "kwh_month": 30
            },
            {
                "house_id": 2,
                "device": "تكييف",
                "watt": 1000,
                "hours_day": 0.5,
                "kwh_month": 15
            }
        ])

    def test_recommendations_assign_correct_priorities(self):

        results = self.make_analysis_results()

        with redirect_stdout(StringIO()):
            recommendations = generate_recommendations(results)

        priorities = recommendations.set_index("device")["priority"]

        self.assertEqual(priorities["تكييف"], "High")
        self.assertEqual(priorities["ثلاجة"], "Medium")
        self.assertEqual(priorities["تلفزيون"], "Low")

    def test_recommendations_are_sorted_by_priority(self):

        results = self.make_analysis_results()

        with redirect_stdout(StringIO()):
            recommendations = generate_recommendations(results)

        orders = recommendations["priority_order"].tolist()

        self.assertEqual(orders, sorted(orders))

    def test_missing_numeric_values_are_rejected(self):

        results = self.make_analysis_results()

        results["high_device_analysis"].loc[
            "تكييف", "contribution_percentage"
        ] = float("nan")

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                generate_recommendations(results)

    def test_missing_analysis_result_is_rejected(self):

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                generate_recommendations({})

    def test_empty_device_analysis_returns_empty_dataframe(self):

        results = {
            "high_device_analysis": pd.DataFrame(
                columns=[
                    "contribution_percentage",
                    "difference"
                ]
            ),
            "usage_comparison": pd.DataFrame(
                columns=["hours_difference"]
            )
        }

        with redirect_stdout(StringIO()):
            recommendations = generate_recommendations(results)

        self.assertTrue(recommendations.empty)

    def test_energy_savings_calculation(self):

        df = self.make_savings_data()

        with redirect_stdout(StringIO()):
            results = estimate_energy_savings(df)

        self.assertAlmostEqual(
            results["estimated_saving_kwh"],
            45.0
        )

        self.assertEqual(results["number_of_houses"], 2)

    def test_savings_do_not_exceed_actual_consumption(self):

        df = pd.DataFrame([
            {
                "house_id": 1,
                "device": "تكييف",
                "watt": 1000,
                "hours_day": 2,
                "kwh_month": 10
            }
        ])

        with redirect_stdout(StringIO()):
            results = estimate_energy_savings(df)

        self.assertAlmostEqual(
            results["estimated_saving_kwh"],
            10.0
        )

    def test_invalid_ac_records_are_reported(self):

        df = self.make_savings_data()

        df.loc[0, "hours_day"] = 25

        with redirect_stdout(StringIO()):
            results = estimate_energy_savings(df)

        self.assertEqual(results["excluded_ac_records"], 1)
        self.assertEqual(results["valid_ac_records"], 1)

    def test_duplicate_household_device_records_are_rejected(self):

        df = pd.DataFrame([
            {
                "house_id": 1,
                "device": "تكييف",
                "watt": 1000,
                "hours_day": 2,
                "kwh_month": 60
            },
            {
                "house_id": 1,
                "device": "تكييف",
                "watt": 1000,
                "hours_day": 3,
                "kwh_month": 90
            }
        ])

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                estimate_energy_savings(df)

    def test_invalid_numeric_values_are_rejected(self):

        df = self.make_savings_data()

        # Allow the column to contain both numbers and text
        df["watt"] = df["watt"].astype(object)

        # Insert an invalid numeric value
        df.loc[0, "watt"] = "invalid"

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                estimate_energy_savings(df)


if __name__ == "__main__":
    unittest.main(verbosity=2)

    