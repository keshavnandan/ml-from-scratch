"""Measure the training loss over multiple steps and a learning rate and write results/training.md.

Run from the repo root:    python scripts/training_report.py

"""

import os
import platform
import random
import sys
import textwrap
from datetime import date
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from micrograd.nn import MLP
from micrograd.train import train

LEARNING_RATES = (0.01, 0.05, 1.0)
STEPS = (10, 50, 100)
HEADERS = ["step count", "loss"]


def format_table(table, block=None):
    """Render rows as a pipe table with every column padded to equal width."""

    # zip(*table) walks the table column by column instead of row by row
    widths = [max(len(cell) for cell in column) for column in zip(*table)]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    separator = "| " + " | ".join("-" * w for w in widths) + " | "
    boundary = "-" + "-".join("-" * (w + 2) for w in widths) + "-"

    body = (
        f"\n{separator}\n".join(
            [
                "\n".join(line(row) for row in table[start : start + block])
                for start in range(1, len(table), block)
            ]
        )
        if block
        else "\n".join(line(row) for row in table[1:])
    )

    return "\n".join(
        [
            boundary,
            line(table[0]),
            separator,
            body,
            boundary,
        ]
    )


def create_reports(total_report):
    final_report = [["step_count", "loss", "learning_rate"]] + [
        [str(i), f"{x:.4f}", str(run["learning_rate"])]
        for run in total_report
        for i, x in enumerate(run["loss"])
        if i == len(run["loss"]) - 1 or i % 10 == 0
    ]

    return final_report


def measure():
    total_report = {}
    best_loss = float("inf")
    best_learning_rate = 0.0
    best_step = 0
    anomalies = []

    for s in STEPS:
        total_report[s] = []
        for learning_rate in LEARNING_RATES:
            rng = random.Random(0)
            model = MLP(3, [4, 4, 1], rng)
            xs = [
                [2.0, 3.0, -1.0],
                [3.0, -1.0, 0.5],
                [0.5, 1.0, 1.0],
                [1.0, 1.0, -1.0],
            ]

            ys = [1.0, -1.0, -1.0, 1.0]
            losses = train(model, xs, ys, s, learning_rate)

            # forward pass again with new weights
            predictions = [model(x) for x in xs]
            final_loss = sum(
                (prediction - target) ** 2
                for prediction, target in zip(predictions, ys)
            )

            losses.append(final_loss.data)
            min_step, min_loss = min(enumerate(losses), key=lambda pair: pair[1])

            if min_loss < best_loss:
                best_loss = min_loss
                best_learning_rate = learning_rate
                best_step = min_step

            if min_loss != pytest.approx(losses[-1]):
                anomalies.append(
                    {
                        "learning_rate": learning_rate,
                        "min_loss": min_loss,
                        "min_steps": min_step,
                        "final_loss": final_loss.data,
                        "total_steps": s,
                    }
                )

            report = {}
            report["learning_rate"] = learning_rate
            report["loss"] = losses
            total_report[s].append(report)

    return {
        "best_loss": best_loss,
        "best_learning_rate": best_learning_rate,
        "best_step": best_step,
        "total_report": total_report,
        "anomalies": anomalies,
    }


def anomalies_table(anomalies):
    if not anomalies:
        return "No anomalies found."
    cols = ["learning_rate", "min_loss", "min_steps", "final_loss", "total_steps"]
    anomaly_table = [cols] + [
        [
            f"{entry["learning_rate"]:.4f}",
            f"{entry["min_loss"]:.4f}",
            str(entry["min_steps"]),
            f"{entry["final_loss"]:.4f}",
            str(entry["total_steps"]),
        ]
        for entry in anomalies
    ]

    return "- these runs ended above their miniumum loss.\n\n" + format_table(
        anomaly_table
    )


def render(r):

    head = textwrap.dedent(f"""\
        # Training check: evaluating the micrograd engine on a training expression

        Generated {date.today().isoformat()} by `scripts/training_report.py`.

        ## What this does

        This runs the model training over a given number of steps and learning rate

        ## Environment

        - Python {platform.python_version()} on {platform.system()} {platform.machine()}

        ## Configuration

        - Steps: {", ".join(str(s) for s in STEPS)}
        - Learning Rates: {", ".join(str(lr) for lr in LEARNING_RATES)}
        - Seeds: random.Random(0), so every case is reproducible

        """)

    tail = (
        textwrap.dedent(f"""\
        
        ## Conclusion

        - Minimum loss calculated: **{r["best_loss"]:.4f}**
        - Learning rate for minimum loss: **{r["best_learning_rate"]}**
        - Step at minimum loss: **{r["best_step"]}**
        
        ## Anomalies
        
        """)
        + anomalies_table(r["anomalies"])
        + textwrap.dedent(f"""\n
        ## Full Report

        """)
    )

    return (
        head
        + tail
        + "\n\n".join(
            [
                f"Total Steps = {steps}\n"
                + format_table(report, (len(report) - 1) // len(runs))
                for steps, runs in r["total_report"].items()
                for report in [create_reports(runs)]
            ]
        )
    )


def main():
    r = measure()
    out_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "training.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(render(r))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
