"""Step 3. Draws Figures 2, 3, 4, S2 and S3 of the paper from the folders data and results.

Figure 1 (map of the sewer model) and Figure S1 (sketch of the test plan) are drawings, not results;
they are only given as images in the folder figures.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scores import rank_correlation, within_factor_2
from sewer_data import DATA, REPOSITORY

RESULTS = REPOSITORY / "results"
OUTPUT = REPOSITORY / "my_results"

BLUE, ORANGE, GREEN, LIGHT_BLUE, GREY = "#0072B2", "#D55E00", "#009E73", "#56B4E9", "#dcdcdc"
STYLES = {"No CL": dict(color=ORANGE, marker="o", linestyle="--"),
          "Replay": dict(color=BLUE, marker="s", linestyle="-"),
          "Expanding Window": dict(color=GREEN, marker="^", linestyle=":")}

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def save(figure, name):
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(figure)
    print(f"written: my_results/{name}.png")


def legend_on_top(figure, axis, columns):
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=columns)
    figure.tight_layout(rect=(0, 0, 1, 0.93))


def figure_2_storms():
    storms = pd.read_csv(DATA / "storms.csv")
    baseline = storms[storms.set == "baseline"]
    future = storms[storms.set.str.startswith("task")]
    original, wetter = future[future.rain_factor == 1], future[future.rain_factor > 1]
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.35), gridspec_kw={"width_ratios": [1.25, 1]})

    left.scatter(baseline.depth_mm, baseline.max_1h_mm, s=30, color="white", edgecolor="black",
                 zorder=4, label="Baseline storms (13)")
    left.scatter(original.depth_mm, original.max_1h_mm, s=24, marker="^", color=ORANGE, edgecolor="black",
                 linewidth=0.5, zorder=3, label="Future storms (55)")
    left.scatter(wetter.depth_mm, wetter.max_1h_mm, s=11, color=LIGHT_BLUE, label="Future, 10–30% more rain")
    left.set(title="(a) Rain", xlabel="Storm depth (mm)", ylabel="Largest 1-h depth (mm)",
             xlim=(0, 800), ylim=(0, 150))
    left.legend(loc="upper right")

    random = np.random.default_rng(0)
    for task in range(1, 5):
        flooding = future[future.set == f"task{task}"].rules_flooding_m3.clip(lower=10) / 1000
        right.boxplot(flooding, positions=[task], widths=0.6, whis=(0, 100),
                      medianprops={"color": "black", "linewidth": 2})
        right.scatter(task + random.uniform(-0.2, 0.2, len(flooding)), flooding, s=8, color=ORANGE, alpha=0.6)
    right.axhline(1, color="black", linestyle="--", linewidth=1)
    right.set(title="(b) Flooding under operating rules", ylabel="Street flooding (thousand m³)", yscale="log",
              xticks=range(1, 5), xticklabels=[f"Task {task}" for task in range(1, 5)])
    right.yaxis.set_major_formatter("{x:g}")
    figure.tight_layout()
    save(figure, "figure_2_storms")


def figure_3_memory():
    scores = pd.read_csv(RESULTS / "scores.csv")
    scores = scores[scores.test == "baseline"]
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.1))
    panels = [("overflow", "R2", 1, "(a) Overflow accuracy, baseline storms", "Overflow R²"),
              ("flooding", "false_alarm_rate", 100, "(b) False alarms, baseline storms",
               "False flooding alarms (% of runs)")]
    for axis, (target, column, factor, title, label) in zip(axes, panels):
        for method, style in STYLES.items():
            chosen = scores[(scores.target == target) & (scores.method == method)]
            values = factor * chosen.pivot(index="task", columns="seed", values=column)
            axis.fill_between(values.index, values.quantile(0.25, axis=1), values.quantile(0.75, axis=1),
                              color=style["color"], alpha=0.18, linewidth=0)
            axis.plot(values.median(axis=1), linewidth=2, markeredgecolor="black", label=method, **style)
        axis.set(title=title, ylabel=label, xlabel="After training on", xticks=range(5),
                 xticklabels=["Baseline", "Task 1", "Task 2", "Task 3", "Task 4"])
    axes[0].set_ylim(0, 1.05)
    legend_on_top(figure, axes[0], 3)
    save(figure, "figure_3_memory")


def add_agreement(axis, limits):
    """1:1 line and the band within a factor of 2."""
    limits = np.array(limits, float)
    axis.fill_between(limits, limits / 2, limits * 2, color=GREY, linewidth=0, label="Within a factor of 2")
    axis.plot(limits, limits, color="black", linewidth=1)
    axis.set(xscale="log", yscale="log", xlim=limits, ylim=limits, aspect="equal")
    axis.xaxis.set_major_formatter("{x:g}")
    axis.yaxis.set_major_formatter("{x:g}")


def figure_4_unseen_storms():
    """Replay, trained up to the task before: one point per storm (median of its 283 settings)."""
    runs = pd.read_csv(RESULTS / "next_task_predictions.csv")
    storms = runs[runs.task != "task1"].groupby("storm").median(numeric_only=True)
    original = storms.index.str.endswith("x1.0")
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 2.8))
    panels = [("overflow", "(a) Total overflow", (20, 4000)), ("untreated", "(b) Untreated overflow", (10, 4000)),
              ("flooding", "(c) Street flooding", (0.1, 4000))]
    for axis, (target, title, limits) in zip(axes, panels):
        swmm, predicted = storms[f"{target}_swmm_m3"], storms[f"{target}_predicted_m3"]
        x, y = (swmm / 1000).clip(lower=limits[0]), (predicted / 1000).clip(lower=limits[0])
        add_agreement(axis, limits)
        axis.scatter(x[original], y[original], s=22, marker="^", color=ORANGE, edgecolor="black", linewidth=0.5,
                     zorder=3, label="Future storms")
        axis.scatter(x[~original], y[~original], s=12, color=LIGHT_BLUE, label="Future, 10–30% more rain")
        share = 100 * within_factor_2(swmm, predicted).mean()
        axis.text(0.97, 0.04, f"{share:.0f}% within\na factor of 2", transform=axis.transAxes, ha="right")
        axis.set(title=title, xlabel="SWMM (thousand m³)")
    axes[0].set_ylabel("Predicted (thousand m³)")
    legend_on_top(figure, axes[0], 3)
    save(figure, "figure_4_unseen_storms")


def figure_s2_ranking():
    scores = pd.read_csv(RESULTS / "scores.csv")
    linear = pd.read_csv(RESULTS / "scores_linear_models.csv")
    scores = pd.concat([scores, linear[linear.method == "Linear, settings only"]])
    scores = scores[(scores.test == "next") & (scores.task >= 2)]
    styles = {**STYLES, "Linear, settings only": dict(color="black", marker="x", linestyle="--")}
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.1))
    for axis, target, title in zip(axes, ("overflow", "flooding"), ("(a) Total overflow", "(b) Street flooding")):
        for method, style in styles.items():
            chosen = scores[(scores.target == target) & (scores.method == method)]
            axis.plot(chosen.groupby("task").rank_correlation.median(), linewidth=2, label=method, **style)
        axis.set(title=title, ylabel="Rank correlation ρ", ylim=(0, 1.02), xticks=[2, 3, 4],
                 xlabel="Task predicted before training on it", xticklabels=["Task 2", "Task 3", "Task 4"])
    legend_on_top(figure, axes[0], 4)
    save(figure, "figure_S2_ranking")


def figure_s3_one_storm():
    """Flooding for all 283 settings of the storm with the median rank correlation."""
    runs = pd.read_csv(RESULTS / "next_task_predictions.csv")
    runs = runs[runs.task != "task1"]
    correlation = {name: rank_correlation(one.flooding_swmm_m3, one.flooding_predicted_m3)
                   for name, one in runs.groupby("storm")}
    correlation = pd.Series(correlation).fillna(0).sort_values()
    median_storm = correlation.index[len(correlation) // 2]
    storm = runs[runs.storm == median_storm]
    x, y = (storm[f"flooding_{kind}_m3"].clip(lower=100) / 1000 for kind in ("swmm", "predicted"))

    figure, axis = plt.subplots(figsize=(3.6, 3.5))
    add_agreement(axis, (min(x.min(), y.min()) / 1.5, max(x.max(), y.max()) * 1.5))
    axis.scatter(x, y, s=12, color=BLUE, alpha=0.6)
    axis.set(xlabel="Flooding in SWMM (thousand m³)", ylabel="Flooding predicted (thousand m³)")
    figure.tight_layout()
    save(figure, "figure_S3_one_storm")


figure_2_storms()
figure_3_memory()
figure_4_unseen_storms()
figure_s2_ranking()
figure_s3_one_storm()
