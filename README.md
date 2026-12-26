# Flight delay early warning

This repository contains the code for *Early Detection of Flight Departure Delays at Held-Out U.S. Airports Under a False-Positive Limit Set on Validation Data*. It covers data acquisition, feature reconstruction, training, calibration, statistical comparisons, and figure generation. The study uses U.S. domestic flights from 2018 through 2025. It reconstructs the information available six, three, and one hour before scheduled departure using archived schedules and an assumed 30-minute weather reporting lag.

The primary analysis selects a LightGBM threshold at each horizon under a 10% validation false-positive rate limit. It then tests the same thresholds at held-out origins in 2025. The joint test requires a recall lower bound of at least 20% and a false-positive rate upper bound of at most 12%.

## Run the tests

Use Python 3.10 on Linux. The full training workflow uses CUDA for some models and for scoring. The unit tests do not require the flight archives.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r scripts/experiment_requirements.txt
python -m unittest discover -s scripts -p 'test_*.py'
```

## Rebuild the study

The repository includes the [experiment configuration](EXPERIMENT_CONFIGURATION.json), [source manifest](DATASET_MANIFEST.csv), [airport assignment](AIRPORT_HOLDOUT_MANIFEST.csv), [weather station mapping](AIRPORT_WEATHER_STATION_MAPPING.csv), and [partition manifest](DATASET_SPLIT_MANIFEST.csv). Keep their original line endings because the pipeline checks file hashes.

The repository excludes manuscripts, raw observations, predictions, and fitted models. For an exact rebuild, restore the 4,009 source files at the paths in the source manifest. Copy `data/audit/observations/` and the historical protocol `03_IEEE_Manuscript_Abstract_Sections_I_III.docx` from the `pipeline/` directory of supplement 11. The final reporting step hashes the protocol. Run these commands from the repository root in a fresh working copy:

```sh
python scripts/preprocess.py
FLIGHT_THREADS=16 python scripts/run_experiment.py
FLIGHT_THREADS=16 python scripts/transfer_checks.py temporal
FLIGHT_THREADS=16 python scripts/transfer_checks.py spatial
```

For a new collection, run [run.py](scripts/run.py) in a separate working directory with a copy of `scripts/`. The acquisition workflow rewrites manifests, and upstream archives may change. The [manuscript figures](scripts/manuscript_figures.py) also require the Census boundary file identified in the script. Add it only after raw file verification.

## Replay the saved decisions

The two replay scripts require the extracted `flight-warning-11/` supplement, including the score files in `primary/` and `S5/`. The repository contains [the primary replay](scripts/primary/replay.py) and [the extension replay](scripts/replay_extensions.py) for inspection. Run the following commands from the extracted supplement root, where both scripts can locate their inputs:

```sh
python -m pip install -r primary/requirements.txt
python -I primary/replay.py
python replay_extensions.py
```
