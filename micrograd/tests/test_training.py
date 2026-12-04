import random
import math
from micrograd.nn import MLP
from micrograd.train import train  # noqa: E402


def test_nn_training():
    """Checks if the losses are converging after running training for a finite number of steps."""

    random.seed(0)
    model = MLP(3, [4, 4, 1])
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]

    ys = [1.0, -1.0, -1.0, 1.0]

    losses = train(model, xs, ys, 50, 0.05)
    assert (
        losses[-1] < 0.1 * losses[0]
    )  # final loss is less than one tenth of loss in first step
    assert len(losses) == 50
    assert math.isfinite(losses[-1])
