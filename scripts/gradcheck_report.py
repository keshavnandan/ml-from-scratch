"""Measure the gradient-check harness and write results/gradcheck.md.

Run from the repo root:    python scripts/gradcheck_report.py

Imports the generator from the test file so there is only one copy of it.
"""

import os
import platform
import random
import sys
import textwrap
from datetime import date
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from micrograd.nn import MLP  # noqa: E402
from micrograd.gradcheck import FD_FLOOR, compare_gradients  # noqa: E402
from micrograd.tests.test_gradcheck import random_expr  # noqa: E402
from scripts.markdown_table import format_table  # noqa: E402

DEPTHS = (2, 5, 8)
CASES_PER_DEPTH = 100
TOTAL_NUMERICAL_RUNS = 20
# Both gradients come from backprop, so there is no finite-difference amplification.
TORCH_FLOOR = 1e-6


def measure():
    rows = [
        [
            "depth",
            "asserted",
            "skipped (output > 1e3)",
            "skipped (saturated)",
            "mean leaves",
            "max leaves",
        ]
    ]

    worst_abs, worst_abs_at = 0.0, None
    worst_rel, worst_rel_at = 0.0, None
    comparisons = 0
    meaningful = 0

    for depth in DEPTHS:
        asserted = skipped_large = skipped_saturated = 0
        leaf_counts = []

        for i in range(CASES_PER_DEPTH):
            seed = 10 * i + 1
            rng = random.Random(seed)
            leaves = []
            v, t = random_expr(depth=depth, rng=rng, leaves=leaves, max_depth=depth)

            if abs(v.data) > 1e3:
                skipped_large += 1
                continue

            v.backward()
            t.backward()

            if max(abs(leaf.gradient) for leaf, _ in leaves) < 1e-3:
                skipped_saturated += 1
                continue

            asserted += 1
            leaf_counts.append(len(leaves))

            for vleaf, tleaf in leaves:
                mine = vleaf.gradient
                ref = tleaf.grad.item()
                diff = abs(mine - ref)
                comparisons += 1

                if diff > worst_abs:
                    worst_abs, worst_abs_at = diff, (depth, seed, mine, ref)

                if abs(ref) > TORCH_FLOOR:
                    meaningful += 1
                    rel = diff / abs(ref)
                    if rel > worst_rel:
                        worst_rel, worst_rel_at = rel, (depth, seed, mine, ref)

        rows.append(
            [
                str(depth),
                str(asserted),
                str(skipped_large),
                str(skipped_saturated),
                f"{(sum(leaf_counts) / len(leaf_counts)):.2f}",
                str(max(leaf_counts)),
            ]
        )

    return {
        "rows": rows,
        "comparisons": comparisons,
        "meaningful": meaningful,
        "worst_abs": worst_abs,
        "worst_abs_at": worst_abs_at,
        "worst_rel": worst_rel,
        "worst_rel_at": worst_rel_at,
    }


def measure_nn():
    """Measure the gradient difference computed by micrograd engine with numerical difference computation."""

    worst_abs_diff, worst_rel_error = 0.0, 0.0
    worst_abs_at = (0, 0, 0.0)
    worst_rel_at = (0, 0, 0.0)
    reports = []
    for i in range(TOTAL_NUMERICAL_RUNS):
        seed = 10 * i + 1
        rng = random.Random(seed)
        model = MLP(3, [4, 4, 1], rng)
        xs = [
            [2.0, 3.0, -1.0],
            [3.0, -1.0, 0.5],
            [0.5, 1.0, 1.0],
            [1.0, 1.0, -1.0],
        ]

        ys = [1.0, -1.0, -1.0, 1.0]
        report = compare_gradients(model, xs, ys)
        if report["worst_abs_diff"] > worst_abs_diff:
            worst_abs_diff = report["worst_abs_diff"]
            worst_abs_at = (seed, *report["worst_abs_at"])

        if report["worst_rel_error"] > worst_rel_error:
            worst_rel_error = report["worst_rel_error"]
            worst_rel_at = (seed, *report["worst_rel_at"])

        reports.append(report)

    return {
        "worst_abs_diff": worst_abs_diff,
        "worst_rel_error": worst_rel_error,
        "worst_abs_at": worst_abs_at,
        "worst_rel_at": worst_rel_at,
        "reports": reports,
        "parameter_comparisons": sum(run["total_params"] for run in reports),
    }


def render(r, rnn):
    total = len(DEPTHS) * CASES_PER_DEPTH
    _, *data_rows = r["rows"]
    asserted = sum(int(row[1]) for row in data_rows)
    big = sum(int(row[2]) for row in data_rows)
    sat = sum(int(row[3]) for row in data_rows)

    abs_depth, abs_seed, abs_mine, abs_ref = r["worst_abs_at"]
    rel_depth, rel_seed, rel_mine, rel_ref = r["worst_rel_at"]

    abs_seed_nn, abs_grad, abs_id = rnn["worst_abs_at"]
    rel_seed_nn, rel_grad, rel_id = rnn["worst_rel_at"]

    reports = rnn["reports"]

    head = textwrap.dedent(f"""\
        # Gradient check

        ## Environment

        - Python {platform.python_version()} on {platform.system()} {platform.machine()}
        - PyTorch {torch.__version__}, float64, CPU


        Generated {date.today().isoformat()} by `scripts/gradcheck_report.py`.

        ## What this checks

        ### micrograd engine vs PyTorch

        The harness builds a random expression tree out of the engine's own
        operations (`+`, `-`, `*`, `/`, `**`, `tanh`) and builds the identical
        expression a second time out of PyTorch float64 tensors. It calls
        `backward()` on both roots and compares every leaf gradient.

        Leaves are sometimes reused inside one tree, so a leaf can feed several
        branches. That is what exercises gradient accumulation in `Value.backward`.

        ### MLP backprop vs. central finite differences

        We compare backprop gradients for a `3 → 4 → 4 → 1` MLP against
        numerical estimates of the gradient of summed squared error over
        four examples. For each parameter `p`, we hold the other parameters
        fixed and recompute the loss `L` at `p + h` and `p - h`.
        The estimate is `(L(p + h) - L(p - h)) / (2 * h)`.

        ## Configuration

        ### micrograd engine vs PyTorch

        - Depths: {", ".join(str(d) for d in DEPTHS)}
        - Cases per depth: {CASES_PER_DEPTH}
        - Seeds: `10 * i + 1` for `i` from 0 to {CASES_PER_DEPTH - 1}
        - Test tolerances: `rel=1e-9, abs=1e-8` (either can satisfy the assertion)

        ### MLP backprop vs. central finite differences

        - Total runs: {TOTAL_NUMERICAL_RUNS}
        - Seeds: `10 * i + 1` for `i` from 0 to {len(reports) - 1}
        - Perturbation size: `h = {reports[0]["h"]:g}`
        - Test tolerances: `rel=1e-8, abs=1e-9` (either can satisfy the assertion)


        ## Coverage

        """)

    tail = textwrap.dedent(f"""\


        We skip gradient comparisons for trees whose output magnitude exceeds
        `1e3` or whose leaf gradients all have magnitudes below `1e-3`.

        ### micrograd engine vs PyTorch

        Total: {total} cases generated, {asserted} included in the gradient
        comparison, {big} skipped for large outputs, and {sat} skipped for
        small leaf gradients. That is
        {r["comparisons"]} individual leaf-gradient comparisons.

        ### MLP backprop vs. central finite differences

        {rnn["parameter_comparisons"]} parameter comparisons across {len(reports)}
        seeded initializations.

        ## Accuracy

        ### micrograd engine vs PyTorch

        - Worst absolute difference: **{r["worst_abs"]:.3e}**
          (depth {abs_depth}, seed {abs_seed}: engine `{abs_mine:.10e}` vs torch `{abs_ref:.10e}`)
        - Worst relative error, restricted to the {r["meaningful"]} comparisons
          where the PyTorch gradient magnitude exceeds {TORCH_FLOOR:g}: **{r["worst_rel"]:.3e}**
          (depth {rel_depth}, seed {rel_seed}: engine `{rel_mine:.10e}` vs torch `{rel_ref:.10e}`)

        The relative error is restricted that way on purpose. Many leaf gradients
        are legitimately near zero, and dividing a tiny absolute difference by a
        tiny reference inflates the ratio without indicating any error. Reported
        across all comparisons the figure would read far worse while the absolute
        differences stayed at rounding level.

        ### MLP backprop vs. central finite differences

        These runs are repeatable on the same platform and Python build.
        The finite-difference estimate divides the difference between two loss values by 2 * h.
        With h = 1e-5, that scales rounding error in the loss difference by 50,000,
        so the reported errors may vary slightly across platforms. The seed and
        parameter index of each worst case may also change.

        - (primary) Worst absolute difference: **{rnn["worst_abs_diff"]:.3e}**
          (seed `{abs_seed_nn}`, index `{abs_id}`, gradient `{abs_grad:.4f}`)
        - (secondary) Worst relative error, restricted to analytic gradients with magnitude above {FD_FLOOR:g}: **{rnn["worst_rel_error"]:.3e}**
          (seed `{rel_seed_nn}`, index `{rel_id}`, gradient `{rel_grad:.4f}`)

        ## Conclusion

        ### micrograd engine vs PyTorch

        The engine's gradients closely match PyTorch on the {asserted}
        expressions included in the gradient comparison, including trees
        that reuse leaves and require gradient accumulation.

        ### MLP backprop vs. central finite differences

        Backprop and finite differences produced closely matching gradients
        across the tested MLP initializations. The maxima above describe
        the observed differences. The test applies its tolerances to each
        gradient pair.

        In a mutation check, changing the `tanh` backward factor from
        `1 - t**2` to `1 - t` caused pytest to fail on the first gradient
        mismatch. A separate check using the same tolerances found that
        all 820 gradient pairs failed across 20 seeded initializations.
        """)

    return head + format_table(r["rows"]) + tail


def main():
    r = measure()
    rnn = measure_nn()

    out_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "gradcheck.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(render(r, rnn))
    print(f"wrote {out_path}")
    print(f"  {r['comparisons']} leaf comparisons (micrograd vs PyTorch)")
    print(f"  worst absolute difference {r['worst_abs']:.3e}")
    print(f"  worst relative error (meaningful gradients) {r['worst_rel']:.3e}")

    print(
        f"  {rnn['parameter_comparisons']} gradient comparisons (micrograd vs numerical difference)"
    )
    print(f"  worst absolute difference {rnn['worst_abs_diff']:.3e}")
    print(f"  worst relative error (meaningful gradients) {rnn['worst_rel_error']:.3e}")


if __name__ == "__main__":
    main()
