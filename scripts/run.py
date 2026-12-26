"""Reproduce the acquisition and the audit. Does not train or select models."""

import argparse

import acquire
import flights
import mapping
import weather
import pilot
import report


def download(phase, workers):
    result = acquire.run(phase, workers)
    acquire.merge()
    if result:
        raise RuntimeError(f"Unverified files for {phase}. Check DATASET_MANIFEST.csv and rerun.")


def run(refresh):
    acquire.merge()
    download("base", 4)
    flights.run(refresh)
    mapping.build()
    download("weather", 8)
    download("buffers", 6)
    download("supplement", 2)
    weather.run(refresh)
    weather.annotate(weather.profiles())
    pilot.run()
    report.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-audit",
        action="store_true",
        help="Recompute monthly and station profiles even if raw checksums are unchanged.",
    )
    run(parser.parse_args().refresh_audit)
