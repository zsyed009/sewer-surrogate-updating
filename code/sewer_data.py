"""Reads the storms and the SWMM runs, and prepares them for the surrogates."""
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parent.parent
DATA = REPOSITORY / "data"

TASKS = ["baseline", "task1", "task2", "task3", "task4"]
SETTINGS = [f"u{i}" for i in range(1, 11)]          # 7 gates and 3 pumps
TARGETS = {"overflow": "overflow_m3",               # total combined sewer overflow
           "untreated": "untreated_m3",             # part that leaves through the bypass gates
           "flooding": "flooding_m3"}               # water that leaves the manholes

CATCHMENT_M2 = 1105.477 * 4046.856                  # 447 ha
HOURS_PER_STEP = 0.25                               # rain is given every 15 minutes


def storm_features(rain):
    """Describes each storm with 14 numbers. rain: one row per storm, in/h every 15 minutes."""
    depth = rain.astype(float) * HOURS_PER_STEP     # inches in each step
    n_storms, n_steps = depth.shape
    step = np.arange(n_steps)
    total = depth.sum(axis=1)
    running_total = np.hstack([np.zeros((n_storms, 1)), depth.cumsum(axis=1)])

    def largest_depth(steps):
        return (running_total[:, steps:] - running_total[:, :-steps]).max(axis=1)

    wet = depth > 0.001
    first_wet = np.where(wet.any(axis=1), wet.argmax(axis=1), 0)
    last_wet = np.where(wet.any(axis=1), n_steps - 1 - wet[:, ::-1].argmax(axis=1), 0)
    peak = depth.argmax(axis=1)

    features = [np.log1p(total)]                                                   # storm depth
    features += [np.log1p(largest_depth(n)) for n in (1, 4, 12, 24, 48, 96)]       # 15 min, 1, 3, 6, 12, 24 h
    features += [(last_wet - first_wet) / n_steps,                                 # duration
                 peak / n_steps,                                                   # time of the peak
                 (depth * step).sum(axis=1) / (total + 1e-9) / n_steps,            # time of the center of the rain
                 first_wet / n_steps,                                              # start of the rain
                 (peak - first_wet) / n_steps,                                     # time from start to peak
                 (depth > 0.0625).sum(axis=1) / n_steps,                           # time above 0.25 in/h
                 np.log1p(largest_depth(4) / (total + 0.001))]                     # share of the rain in the wettest hour
    return np.stack(features, axis=1).astype(np.float32)


def load_runs(name, target):
    """Reads the SWMM runs of one task ('baseline', 'task1' ... 'task4' or 'nonflooding').

    Returns a table with one row per run (storm, split, SWMM volume, rain volume)
    and the inputs of the surrogate (14 storm features and 10 settings)."""
    runs = pd.read_csv(DATA / f"runs_{name}.csv")
    rain = pd.read_csv(DATA / "rain.csv", index_col="storm").astype(np.float32)
    row = rain.index.get_indexer(runs.storm)

    inputs = np.hstack([storm_features(rain.values)[row], runs[SETTINGS].values.astype(np.float32)])
    rain_volume = rain.values.sum(axis=1) * HOURS_PER_STEP * 0.0254 * CATCHMENT_M2
    table = pd.DataFrame({"storm": runs.storm, "split": runs.split,
                          "swmm": runs[TARGETS[target]].astype(np.float32),
                          "rain_volume": rain_volume[row]})
    return table, inputs


class Scaler:
    """Standardizes the inputs and log(1 + volume). Uses the baseline training runs only."""

    def __init__(self, inputs, volumes):
        self.input_mean = inputs.mean(axis=0)
        self.input_std = np.maximum(inputs.std(axis=0), 1e-6)
        log_volume = np.log1p(volumes)
        self.volume_mean, self.volume_std = log_volume.mean(), log_volume.std()

    def scale_inputs(self, inputs):
        return ((inputs - self.input_mean) / self.input_std).astype(np.float32)

    def scale_volumes(self, volumes):
        return ((np.log1p(volumes) - self.volume_mean) / self.volume_std).astype(np.float32)

    def to_volumes(self, scaled):
        """Back to m3. The limit (exp(27), far above any real volume) only avoids number overflow."""
        return np.expm1(np.minimum(scaled * self.volume_std + self.volume_mean, 27.0))
