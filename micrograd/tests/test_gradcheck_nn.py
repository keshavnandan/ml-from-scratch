import random
import pytest
from micrograd.engine import Value
from micrograd.nn import MLP
from micrograd.gradcheck import compare_gradients
from micrograd.gradcheck import numerical_gradient

REL_TOLERANCE = 1e-8
ABS_TOLERANCE = 1e-9


def test_numerical_gradient_on_known_derivative():
    """Check the checker against a closed-form derivative."""

    a = Value(5.0)
    # expression is 4 * a * a * a, derivative is 12 * a * a
    loss_fn = lambda: 4 * a.data * a.data * a.data
    ngrad = numerical_gradient(loss_fn, a)
    assert ngrad == pytest.approx(300.0)
    assert a.data == 5.0


def test_nn_gradients_match_finite_differences():
    """Every MLP parameter's backprop gradient matches its FD estimate."""

    for i in range(20):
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
        assert len(report["param_index"]) == len(model.parameters())
        assert report["meaningful_params"] > 0

        for i, (grad, ngrad) in enumerate(report["param_index"]):
            diff = abs(grad - ngrad)
            assert grad == pytest.approx(
                ngrad, rel=REL_TOLERANCE, abs=ABS_TOLERANCE
            ), f"param mismatch at index={i}, analytic_gradient={grad}, numeric_gradient={ngrad}, abs_diff={diff}, relative_error={diff/abs(grad) if abs(grad) > 0 else "N/A"}"
