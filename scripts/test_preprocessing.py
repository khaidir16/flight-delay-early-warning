import unittest
from datetime import datetime, timedelta, timezone

from features import (
    C,
    CORE,
    F,
    W,
    ID,
    audit_partition,
    fitting_view,
    mask,
    pl,
    select_reports,
    split_expr,
    verify_times,
    calendar,
)
from prepare import allocation, clocks, phase


class Protocol(unittest.TestCase):
    def test_assignment_order_and_endpoints(self):
        counts = {i: i // 2 for i in range(1, 36)}
        draw = allocation(counts)
        self.assertEqual(draw, allocation(dict(reversed(list(counts.items())))))
        self.assertEqual(sum(r[2] for r in draw.values()), 9)
        routes = pl.DataFrame(dict(origin=[1, 2, 2, 3], dest=[2, 1, 2, 2]))
        for stage, groups in [
            ("train", ["held_out", "held_out", "train", "train"]),
            ("test", ["test_unseen", "test_other", "test_seen", "test_other"]),
        ]:
            self.assertEqual(
                routes.select(split_expr(stage, [1], [2])).to_series().to_list(), groups
            )
        self.assertEqual(phase("2021-12"), "refit_bridge")
        self.assertEqual(phase("2024-12"), "embargo")

    def test_signed_delay_across_dst_and_midnight(self):
        x = pl.DataFrame(
            dict(
                tz=["America/New_York"] * 5,
                FlightDate=["2024-03-10", "2024-03-10", "2024-11-03", "2024-02-29", "2025-01-01"],
                minute=[115, 150, 90, 1435, 1440],
                delay=[15, 10, 12, 5, 2],
                DepTime=["0310", "0300", "0142", "2400", "0002"],
            )
        )
        out = clocks(x)
        self.assertEqual(out["consistent"].to_list(), [True, None, None, True, None])
        self.assertTrue(out["overnight"][3])

    def test_asof_eligibility_and_missingness(self):
        cutoff = datetime(2025, 1, 1, tzinfo=timezone.utc)
        flights = pl.DataFrame({"cutoff_utc": [cutoff] * 5, "station": ["x", "y", "z", None, "w"]})
        for lag in (15, 30, 60):
            obs = pl.DataFrame(
                {
                    "station": ["z", "y", "x", "x", "w"],
                    "obs": [cutoff - timedelta(minutes=i) for i in (121, 120, lag, lag - 1, -1)],
                    **{k: [1.0] * 5 for k in CORE},
                }
            ).with_columns(C("obs").shift(-1).over("station").alias("next_obs"))
            v = mask(select_reports(flights, obs, lag))
            self.assertEqual(v["age_min"].to_list(), [lag, 120, None, None, None])
            self.assertEqual(v["visibility_missing"].to_list(), [False, False, True, True, True])
            joined = flights.hstack(v)
            verify_times(joined, lag)
            with self.assertRaises(ValueError):
                verify_times(joined.with_columns(C("available_utc") + timedelta(minutes=1)), lag)

    def test_reject_contamination_and_future_labels(self):
        for stage in [
            "tune",
            "validation",
            "calibration",
            "test_seen",
            "test_unseen",
            "refit_bridge",
        ]:
            with self.assertRaises(ValueError):
                fitting_view(stage)
        t = datetime(2025, 1, 1, tzinfo=timezone.utc)
        x = pl.DataFrame(
            dict(
                service_date=[t.date()],
                origin=[2],
                dest=[1],
                minute=[0],
                flight_no=[3],
                carrier=[4],
                distance_mi=[500.0],
                scheduled_utc=[t],
                cutoff_utc=[t - timedelta(hours=6)],
                y=[1],
            )
        )
        with self.assertRaises(ValueError):
            audit_partition(x, "train", "2025-01", [1], [2], 6)
        with self.assertRaises(ValueError):
            audit_partition(x, "test_seen", "2025-01", [1], [2], 6)
        with self.assertRaises(ValueError):
            audit_partition(pl.concat([x, x]), "test_unseen", "2025-01", [2], [1], 6)
        self.assertTrue(
            calendar(x).select(F).equals(calendar(x.with_columns(pl.lit(0).alias("y"))).select(F))
        )
        self.assertFalse(
            set(F + W)
            & (
                set(ID) - {"carrier"}
                | {"early_delay", "y", "DepDelay", "Diverted", "DepTime", "k_endpoints"}
            )
        )


if __name__ == "__main__":
    unittest.main()
