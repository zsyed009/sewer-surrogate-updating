"""Step 1. Trains the surrogates task by task and tests them.

Example:  python code/1_train_and_test.py --target flooding --method Replay --seeds 1

After the baseline storms and after each task, the surrogate is tested on
    next         all runs of the following task, which it has never seen
    baseline     the test runs of the baseline storms (does it forget?)
    held-out     the test storms of the task it has just learned
    nonflooding  storms that did not flood in SWMM (after Task 4 only)
"""
import argparse

import numpy as np
import pandas as pd

from scores import limit_to_rain, score
from sewer_data import REPOSITORY, TARGETS, TASKS, Scaler, load_runs
from surrogates import METHODS, Surrogate, set_seed


def training_runs(name):
    """Scaled inputs and volumes of the training runs of one task."""
    runs, inputs = data[name]
    chosen = (runs.split == "train").values
    return scaler.scale_inputs(inputs[chosen]), scaler.scale_volumes(runs.swmm.values[chosen])


def predict(surrogate, name):
    """Predicted volumes (m3) of all runs of one task."""
    runs, inputs = data[name]
    volumes = scaler.to_volumes(surrogate.predict(scaler.scale_inputs(inputs)))
    return limit_to_rain(volumes, runs.rain_volume.values)


def test(surrogate, last_task):
    """Runs all tests after training on task number `last_task` (0 = baseline storms)."""
    tests = [("baseline", "baseline", last_task)]
    if last_task > 0:
        tests.append(("held-out", TASKS[last_task], last_task))
    if last_task < 4:
        tests.append(("next", TASKS[last_task + 1], last_task + 1))
    else:
        tests.append(("nonflooding", "nonflooding", last_task))

    for test_name, data_name, task in tests:
        runs = data[data_name][0]
        predicted = predict(surrogate, data_name)
        if test_name == "next":
            next_task_predictions.setdefault(data_name, []).append(predicted)
        else:
            chosen = (runs.split == "test").values
            runs, predicted = runs[chosen], predicted[chosen]
        result = score(runs, predicted)
        results.append({"target": options.target, "method": options.method, "seed": seed,
                        "test": test_name, "task": task, **result})
        print(f"seed {seed}, trained up to {TASKS[last_task]:8s}  test {test_name:11s}"
              f"  within a factor of 2: {100 * result['within_factor_2']:3.0f}%", flush=True)


# ---- options and data
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--target", choices=list(TARGETS), default="overflow")
parser.add_argument("--method", choices=METHODS, default="Replay")
parser.add_argument("--seeds", type=int, default=10, help="number of repeated trainings")
parser.add_argument("--epochs", type=int, default=40)
options = parser.parse_args()

data = {name: load_runs(name, options.target) for name in TASKS + ["nonflooding"]}
runs, inputs = data["baseline"]
chosen = (runs.split == "train").values
scaler = Scaler(inputs[chosen], runs.swmm.values[chosen])
n_inputs = inputs.shape[1]

# ---- training
results, next_task_predictions = [], {}
for seed in range(options.seeds):
    # first model: the 13 baseline storms
    set_seed(seed)
    first = Surrogate(options.method, n_inputs, options.epochs)
    first.train(*training_runs("baseline"), first_task=True)

    set_seed(seed)
    surrogate = Surrogate(options.method, n_inputs, options.epochs)
    surrogate.network.load_state_dict(first.network.state_dict())
    surrogate.remember(*training_runs("baseline"))
    test(surrogate, 0)

    # updates: Tasks 1 to 4
    for number in range(1, 5):
        if options.method == "Expanding Window":
            set_seed(100 * seed + number)
            seen = [training_runs(name) for name in TASKS[:number + 1]]
            surrogate = Surrogate(options.method, n_inputs, options.epochs)
            surrogate.train(np.concatenate([x for x, _ in seen]), np.concatenate([y for _, y in seen]))
        else:
            surrogate.train(*training_runs(TASKS[number]))
            surrogate.remember(*training_runs(TASKS[number]))
        test(surrogate, number)

# ---- output
folder = REPOSITORY / "my_results"
folder.mkdir(exist_ok=True)
ending = f"{options.target}_{options.method.replace(' ', '_')}.csv"
pd.DataFrame(results).to_csv(folder / f"scores_{ending}", index=False)

# next-task predictions: median of the repeated trainings
tables = []
for name, predictions in next_task_predictions.items():
    runs = data[name][0]
    tables.append(pd.DataFrame({"task": name, "storm": runs.storm, "swmm_m3": runs.swmm,
                                "predicted_m3": np.median(predictions, axis=0)}))
pd.concat(tables).to_csv(folder / f"next_task_predictions_{ending}", index=False, float_format="%.6g")
print("The scores and the next-task predictions are in the folder my_results.")
