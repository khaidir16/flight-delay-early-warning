import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from acquire import verify
from flights import KEY
from pilot import asof, utc_schedule
from weather import CORE, RANGES, accepted


class TemporalAudit(unittest.TestCase):
    def test_iem_historical_code_and_exclusive_end(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "PBI.csv"
            for stamp, code in [
                ("2025-09-02 23:53", "KPBI"),
                ("2025-09-03 00:00", "KPBI"),
                ("2025-09-01 12:00", "KATL"),
            ]:
                path.write_text(f"station,valid,metar\nDJT,{stamp},{code} AUTO\n")
                args = (path, path, "IEM", "2025-08-29/2025-09-03", "KDJT")
                if code == "KPBI" and stamp.endswith("23:53"):
                    self.assertEqual(verify(*args), path.stat().st_size)
                else:
                    with self.assertRaises(ValueError):
                        verify(*args)

    def test_cutoff_is_inclusive_without_looking_forward(self):
        departure = datetime(2025, 1, 1, 5, 15)
        flights = pl.DataFrame({"station": ["A", "B", "C", "D"], "scheduled": [departure] * 4})
        for h in [6, 3, 1]:
            for lag in [15, 30, 60]:
                obs = pl.DataFrame(
                    {
                        "station": ["A", "B", "C", "D", "C"],
                        "utc": [
                            departure - timedelta(hours=h, minutes=m)
                            for m in [121, 120, lag, lag - 1, 0]
                        ],
                        **{k: [True] * 5 for k in CORE},
                    }
                )
                result = asof(flights, obs, h, lag)
                self.assertEqual(
                    (result["matched"], result["min_age"], result["max_age"]), (2, lag, 120)
                )

    def test_dst_quarantine_and_midnight(self):
        x = pl.DataFrame(
            {
                **{k: ["1"] * 4 for k in KEY},
                "FlightDate": ["2024-03-10", "2024-11-03", "2024-02-29", "2024-03-10"],
                "CRSDepTime": ["0230", "0130", "2345", "0155"],
                "DepTime": ["0330", "0140", "2400", "0310"],
                "DepDelay": [60, 10, 15, 15],
                "tz": ["America/New_York"] * 4,
                "station": ["A"] * 4,
            }
        )
        result = utc_schedule(x)
        self.assertEqual(result["scheduled"].null_count(), 2)
        self.assertEqual(result["consistent"].to_list(), [None, None, True, True])

    def test_mixed_sources_and_invalid_qc(self):
        k = "temperature"
        x = pl.DataFrame(
            {
                k: [9.0] * 5,
                k + "_Source_Code": ["343", "223", "343", "223", "999"],
                k + "_Report_Type": ["FM15", "FM16", "FM15", "FM12", "FM15"],
                k + "_Measurement_Code": [""] * 5,
                k + "_Quality_Code": ["5", "1", "6", "1", "1"],
                k
                + "_Source_Station_ID": [
                    "ICAO-KCYS",
                    "ICAO-KFEW",
                    "ICAO-KCYS",
                    "ICAO-KCYS",
                    "ICAO-KCYS",
                ],
            }
        )
        self.assertEqual(
            x.select(accepted(k, RANGES[0], ["ICAO-KCYS"]))[k].to_list(),
            [9.0, None, None, None, None],
        )


if __name__ == "__main__":
    unittest.main()
