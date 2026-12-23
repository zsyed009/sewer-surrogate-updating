"""Step 2. Two simple models to compare the surrogates with.

    Linear, settings only       log(1 + volume) from the 10 gate and pump settings
    Linear, settings and storm  the same with the 14 storm features

For each task they use the training runs of the baseline storms and of all earlier tasks,
and they are tested on all runs of the task (the "next" test of step 1).
"""
import numpy as np
import pandas as pd

from scores import limit_to_rain, score
from sewer_data import REPOSITORY, TARGETS, TASKS, load_runs


def linear_model(x_train, volumes, x_test):
    """Least squares on standardized inputs."""
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-9

    def with_constant(x):
        return np.hstack([np.ones((len(x), 1)), (x - mean) / std])

    coefficients = np.linalg.lstsq(with_constant(x_train), np.log1p(volumes), rcond=None)[0]
    return np.expm1(np.minimum(with_constant(x_test) @ coefficients, 27))    # the limit only avoids number overflow


results = []
for target in TARGETS:
    data = [load_runs(name, target) for name in TASKS]
    for task in range(1, 5):
        seen = [(inputs[runs.split == "train"], runs.swmm[runs.split == "train"]) for runs, inputs in data[:task]]
        x_train = np.concatenate([x for x, _ in seen]).astype(float)
        volumes = np.concatenate([v for _, v in seen]).astype(float)
        runs, inputs = data[task]
        for model, columns in (("Linear, settings only", slice(14, 24)), ("Linear, settings and storm", slice(0, 24))):
            predicted = linear_model(x_train[:, columns], volumes, inputs[:, columns].astype(float))
            results.append({"target": target, "method": model, "test": "next", "task": task,
                            **score(runs, limit_to_rain(predicted, runs.rain_volume.values))})

folder = REPOSITORY / "my_results"
folder.mkdir(exist_ok=True)
table = pd.DataFrame(results)
table.to_csv(folder / "scores_linear_models.csv", index=False)
print(table.round(2).to_string(index=False))
