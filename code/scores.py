"""Compares predicted volumes with SWMM."""
import numpy as np
import pandas as pd

THRESHOLD = 1000.0      # m3; smaller volumes count as "no flooding" or "no overflow"


def limit_to_rain(predicted, rain_volume):
    """A predicted volume cannot be negative or larger than the rain that falls on the catchment."""
    return np.clip(predicted, 0, rain_volume)


def within_factor_2(swmm, predicted):
    """True where the prediction is within a factor of 2 of SWMM, or both are below the threshold."""
    close = (predicted <= 2 * swmm) & (predicted >= swmm / 2)
    both_small = (swmm < THRESHOLD) & (predicted < THRESHOLD)
    return close | both_small


def rank_correlation(swmm, predicted):
    """Spearman correlation over the settings of one storm (no value if all volumes are the same)."""
    swmm, predicted = pd.Series(np.asarray(swmm)), pd.Series(np.asarray(predicted))
    if swmm.nunique() == 1 or predicted.nunique() == 1:
        return np.nan
    return swmm.corr(predicted, method="spearman")


def median_rank_correlation(swmm, predicted, storm):
    """The rank correlation of the median storm. Storms with 5 runs or fewer are left out."""
    table = pd.DataFrame({"swmm": swmm, "predicted": predicted, "storm": storm})
    values = [rank_correlation(one.swmm, one.predicted) for _, one in table.groupby("storm") if len(one) > 5]
    values = [value for value in values if not np.isnan(value)]
    return np.median(values) if values else np.nan


def score(runs, predicted):
    """All scores of one test. runs: table from load_runs."""
    swmm = runs.swmm.values
    error = swmm - predicted
    large = swmm > THRESHOLD
    alarm = predicted > THRESHOLD
    return {"R2": 1 - np.sum(error ** 2) / np.sum((swmm - swmm.mean()) ** 2),
            "nRMSE_percent": 100 * np.sqrt(np.mean(error ** 2)) / swmm.mean(),
            "within_factor_2": within_factor_2(swmm, predicted).mean(),
            "rank_correlation": median_rank_correlation(swmm, predicted, runs.storm.values),
            "hit_rate": alarm[large].mean() if large.any() else np.nan,
            "false_alarm_rate": alarm[~large].mean() if (~large).any() else np.nan}
