# Keeping a neural sewer surrogate up to date as future storms arrive

Data, code and figures of the paper *Keeping a neural sewer surrogate up to date as future storms arrive: what it can and cannot predict*.

A **surrogate** is a small neural network that learns from many runs of a sewer model (SWMM) and then predicts the result of a new run in a fraction of a second. This repository answers two questions:

1. How can a surrogate be updated when new, heavier storms arrive, without forgetting the old ones?
2. How well does it predict storms it has never seen?

![Predictions for unseen storms against SWMM](figures/figure_4_unseen_storms.png)

*Each point is one storm that the surrogate had never seen (Replay method, median over 283 gate and pump settings).*

## What is in the folders

| Folder | Content |
|---|---|
| `data` | The storms, their rain, and the results of 72,003 SWMM runs. See [data/README.md](data/README.md) for every column. |
| `code` | Three short scripts to run, and three files with the functions they use. |
| `results` | The scores and predictions behind the figures of the paper. |
| `figures` | The figures of the paper (Figures 1–4 and S1–S3). |

The SWMM model itself and the trained networks are not included. The networks can be trained again with the scripts.

## How to run it

Python 3.11, 3.12 or 3.13 is needed. The scripts were tested with Python 3.13 and the package versions in `requirements.txt`.

```
pip install -r requirements.txt
python code/1_train_and_test.py --target flooding --method Replay --seeds 1
python code/2_linear_models.py
python code/3_make_figures.py
```

Everything the scripts write goes to a new folder, `my_results`. The files in `results` and `figures` are not changed.

| Script | What it does | Time on a laptop |
|---|---|---|
| `1_train_and_test.py` | Trains one update method, storm group by storm group, and tests it after each step | 5–15 minutes per seed (30 minutes or more for VCL) |
| `2_linear_models.py` | Two simple linear models, for comparison | under 1 minute |
| `3_make_figures.py` | Draws Figures 2, 3, 4, S2 and S3 | under 1 minute |

Options of the first script:

- `--target`: `overflow` (total), `untreated` (overflow through the bypass gates) or `flooding` (water leaving the manholes)
- `--method`: one of the six methods below
- `--seeds`: number of repeated trainings (the paper uses 10 and reports the median)

Your scores will differ slightly from those in `results`, because computers round differently during training.

## The six update methods

| Method | Idea |
|---|---|
| `No CL` | Train on the new storms only |
| `Expanding Window` | Train a new model on all storms so far |
| `EWC` | Keep the weights that mattered for earlier storms close to their old values |
| `Replay` | Mix a few stored runs of earlier storms into the training |
| `VCL` | Bayesian network; the old weights are the starting belief for the new storms |
| `VCL+Replay` | VCL with stored runs |

CL stands for continual learning. The paper trains all six methods for total overflow and flooding, and the first two and Replay for untreated overflow.

## How the test works

1. The surrogate first learns 13 **baseline storms**.
2. Then four **tasks** arrive in time order (2011–2100). Each task has 13 or 14 future storms, and each storm comes in four versions: as projected and with 10, 20 and 30% more rain.
3. **Before** it is trained on a task, the surrogate predicts it. This is the test on unseen storms (`next`).
4. **After** each task, it is tested again on the baseline storms (`baseline`) and on three storms of the task that were kept out of the training (`held-out`).
5. At the end, it is tested on 758 candidate storms that hardly flood or do not flood at all (`nonflooding`).

All versions of one future storm are always in the same part (training, validation or test). The runs of the baseline storms are split at random.

## Code files

| File | Content |
|---|---|
| `sewer_data.py` | Reads the data; turns the rain of a storm into 14 numbers; scales inputs and volumes |
| `surrogates.py` | The networks and the six update methods |
| `scores.py` | Accuracy measures: R², nRMSE, share within a factor of 2, rank correlation, hits and false alarms |

## Source of the future storms

The future storms come from the NA-CORDEX climate simulations (RCP 8.5): Mearns et al. 2017, *The NA-CORDEX Dataset, Version 1.0*, https://doi.org/10.5065/D6SJ1JCH. Please also cite this dataset if you use the storms.
