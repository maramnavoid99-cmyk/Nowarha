
import unittest
import pandas as pd

from contextlib import redirect_stdout
from io import StringIO

from src.analysis import analyze_households


def make_record(
    house_id=1,
    device="تلفزيون",
    watt=200,
    hours_day=1,
    kwh_month=6
):
    return {
        "house_id": house_id,
        "device": device,
        "watt": watt,
        "hours_day": hours_day,
        "kwh_month": kwh_month
    }


class TestHouseholdAnalysis(unittest.TestCase):

    def analyze(self, records):
        df = pd.DataFrame(records)

        with redirect_stdout(StringIO()):
            return analyze_households(df)

    def test_equal_consumption_households_get_same_level(self):
        records = [
            make_record(house_id=1, kwh_month=6),
            make_record(house_id=2, kwh_month=6),
            make_record(house_id=3, kwh_month=6),
            make_record(house_id=4, kwh_month=6)
        ]

        results = self.analyze(records)

        levels = results["house_classification"][
            "consumption_level"
        ]

        self.assertEqual(levels.nunique(), 1)
        self.assertTrue((levels == "Low").all())

    def test_one_house_is_classified_as_medium(self):
        records = [
            make_record(house_id=1)
        ]

        results = self.analyze(records)

        level = results["house_classification"].iloc[0][
            "consumption_level"
        ]

        self.assertEqual(level, "Medium")

    def test_two_houses_are_classified_as_medium(self):
        records = [
            make_record(house_id=1, kwh_month=6),
            make_record(house_id=2, kwh_month=12)
        ]

        results = self.analyze(records)

        levels = results["house_classification"][
            "consumption_level"
        ]

        self.assertTrue((levels == "Medium").all())

    def test_duplicate_household_device_records_are_rejected(self):
        records = [
            make_record(house_id=1),
            make_record(house_id=1, kwh_month=12)
        ]

        df = pd.DataFrame(records)

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                analyze_households(df)

    def test_negative_consumption_is_rejected(self):
        records = [
            make_record(kwh_month=-5)
        ]

        df = pd.DataFrame(records)

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                analyze_households(df)

    def test_invalid_operating_hours_are_rejected(self):
        records = [
            make_record(hours_day=25)
        ]

        df = pd.DataFrame(records)

        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                analyze_households(df)

    def test_above_average_count_uses_distinct_households(self):
        records = []

        for house_id in range(1, 19):
            records.append(
                make_record(
                    house_id=house_id,
                    kwh_month=6
                )
            )

        records.append(
            make_record(
                house_id=19,
                kwh_month=100
            )
        )

        records.append(
            make_record(
                house_id=20,
                kwh_month=200
            )
        )

        results = self.analyze(records)

        summary = results["device_anomaly_summary"]

        self.assertEqual(
            summary.loc["تلفزيون", "houses_above_average"],
            2
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
