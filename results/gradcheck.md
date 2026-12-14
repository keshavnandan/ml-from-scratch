# Gradient check

## Environment

- Python 3.12.13 on Darwin arm64
- PyTorch 2.14.0, float64, CPU


Generated 2026-12-14 by `scripts/gradcheck_report.py`.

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

- Depths: 2, 5, 8
- Cases per depth: 100
- Seeds: `10 * i + 1` for `i` from 0 to 99
- Test tolerances: `rel=1e-9, abs=1e-8` (either can satisfy the assertion)

### MLP backprop vs. central finite differences

- Total runs: 20
- Seeds: `10 * i + 1` for `i` from 0 to 19
- Perturbation size: `h = 1e-05`
- Test tolerances: `rel=1e-8, abs=1e-9` (either can satisfy the assertion)


## Coverage

| depth | asserted | skipped (output > 1e3) | skipped (saturated) | mean leaves | max leaves |
| ----- | -------- | ---------------------- | ------------------- | ----------- | ---------- |
| 2     | 92       | 0                      | 8                   | 2.03        | 4          |
| 5     | 93       | 1                      | 6                   | 3.87        | 12         |
| 8     | 90       | 5                      | 5                   | 6.63        | 29         |

We skip gradient comparisons for trees whose output magnitude exceeds
`1e3` or whose leaf gradients all have magnitudes below `1e-3`.

### micrograd engine vs PyTorch

Total: 300 cases generated, 275 included in the gradient
comparison, 6 skipped for large outputs, and 19 skipped for
small leaf gradients. That is
1144 individual leaf-gradient comparisons.

### MLP backprop vs. central finite differences

820 parameter comparisons across 20
seeded initializations.

## Accuracy

### micrograd engine vs PyTorch

- Worst absolute difference: **9.095e-13**
  (depth 8, seed 421: engine `0.0000000000e+00` vs torch `9.0949470177e-13`)
- Worst relative error, restricted to the 1071 comparisons
  where the PyTorch gradient magnitude exceeds 1e-06: **2.005e-09**
  (depth 8, seed 491: engine `-1.7434852361e-06` vs torch `-1.7434852396e-06`)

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

- (primary) Worst absolute difference: **7.522e-09**
  (seed `61`, index `0`, gradient `3.7666`)
- (secondary) Worst relative error, restricted to analytic gradients with magnitude above 0.001: **1.817e-08**
  (seed `121`, index `2`, gradient `0.0041`)

## Conclusion

### micrograd engine vs PyTorch

The engine's gradients closely match PyTorch on the 275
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
