
import unittest
import pandas as pd

from contextlib import redirect_stdout
from io import StringIO

from src.data_cleaning import inspect_data, APPROVED_DEVICES


def make_record(
    house_id=1,
    device="تلفزيون",
    hours_day=1,
    kwh_month=6,
    watt=None
):
    if watt is None:
        watt = APPROVED_DEVICES[device]

    return {
        "house_id": house_id,
        "device": device,
        "watt": watt,
        "hours_day": hours_day,
        "kwh_month": kwh_month
    }


class TestDataCleaningRules(unittest.TestCase):

    def clean(self, records):
        df = pd.DataFrame(records)

        with redirect_stdout(StringIO()):
            cleaned = inspect_data(df)

        return cleaned

    def test_zero_hours_is_valid(self):
        records = [
            make_record(hours_day=0, kwh_month=0)
        ]

        cleaned = self.clean(records)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["hours_day"], 0)

    def test_incorrect_device_power_is_removed(self):
        records = [
            make_record(watt=500)
        ]

        cleaned = self.clean(records)

        self.assertEqual(len(cleaned), 0)

    def test_duplicate_household_device_records_are_removed(self):
        records = [
            make_record(
                house_id=1,
                hours_day=1,
                kwh_month=6
            ),
            make_record(
                house_id=1,
                hours_day=2,
                kwh_month=12
            )
        ]

        cleaned = self.clean(records)

        self.assertEqual(len(cleaned), 0)

    def test_incomplete_household_is_reported_not_deleted(self):
        records = [
            make_record(house_id=1)
        ]

        cleaned = self.clean(records)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["house_id"], 1)

    def test_inconsistent_energy_is_reported_not_removed(self):
        records = [
            make_record(
                hours_day=1,
                kwh_month=10
            )
        ]

        cleaned = self.clean(records)

        self.assertEqual(len(cleaned), 1)

        self.assertAlmostEqual(
            cleaned.iloc[0]["difference"],
            4.0
        )

    def test_original_dataframe_is_not_modified(self):
        original = pd.DataFrame([
            make_record()
        ])

        original_copy = original.copy(deep=True)

        with redirect_stdout(StringIO()):
            inspect_data(original)

        pd.testing.assert_frame_equal(
            original,
            original_copy
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
