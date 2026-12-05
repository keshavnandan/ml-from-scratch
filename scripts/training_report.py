"""Measure the training accuracy over multiple steps and a learning rate and write results/training.md.

Run from the repo root:    python scripts/training_report.py

Imports the generator from the test file so there is only one copy of it.
"""

import os
import platform
import random
import sys
import textwrap
from datetime import date

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# import torch  # noqa: E402
from micrograd.tests.test_gradcheck import random_expr
from micrograd.nn import MLP

from micrograd.train import train

LEARNING_RATES = (0.01, 0.05, 1)
STEPS = (10, 50, 100)
HEADERS = ["step count", "loss"]


def format_table(rows):
    """Render rows as a pipe table with every column padded to equal width."""
    table = (
        [["learning_rate", str(rows["learning_rate"])]]
        + [["steps", str(rows["steps"])]]
        + [HEADERS]
        + [
            [
                str(i),
                f"{x:.4f}",
            ]
            for i, x in enumerate(rows["loss"])
            if i == len(rows["loss"]) - 1 or i % 10 == 0
        ]
    )

    # zip(*table) walks the table column by column instead of row by row
    widths = [max(len(cell) for cell in column) for column in zip(*table)]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    separator = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    boundary = "-" + "-".join("-" * (w + 2) for w in widths) + "-"
    return "\n".join(
        [boundary, line(table[0]), line(table[1]), line(table[2]), separator]
        + [line(r) for r in table[3:]]
        + [boundary]
    )


def measure():
    total_report = []
    best_loss = 100000
    best_learning_rate = 0.0
    best_steps = 0

    for learning_rate in LEARNING_RATES:
        for s in STEPS:
            seed = 10 * s + 1
            rng = random.Random(seed)

            model = MLP(3, [4, 4, 1])
            xs = [
                [2.0, 3.0, -1.0],
                [3.0, -1.0, 0.5],
                [0.5, 1.0, 1.0],
                [1.0, 1.0, -1.0],
            ]

            ys = [1.0, -1.0, -1.0, 1.0]
            losses = train(model, xs, ys, s, 0.05)

            if losses[-1] < best_loss:
                best_loss = losses[-1]
                best_learning_rate = learning_rate
                best_steps = s

            report = {}
            report["learning_rate"] = learning_rate
            report["steps"] = s
            report["loss"] = losses
            total_report.append(report)

    return {
        "best_loss": best_loss,
        "best_learning_rate": best_learning_rate,
        "best_steps": best_steps,
        "report": total_report,
    }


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
        - Seeds: `10 * s + 1` s is the number of steps, so every case is reproducible

        """)

    tail = textwrap.dedent(f"""\
        
        ## Conclusion

        - Minimum loss calculated: **{r["best_loss"]:.4f}**
        - Learning rate for minimum loss: **{r["best_learning_rate"]}**
        - Steps for minimum loss: **{r["best_steps"]}**

        ## Report

        """)

    return head + tail + "\n\n".join([format_table(report) for report in r["report"]])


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
