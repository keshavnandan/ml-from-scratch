from micrograd.train import squared_error_loss

# Finite differences can amplify rounding in the loss, so use a higher cutoff.
FD_FLOOR = 1e-3


def make_loss_fn(model, xs, ys):
    """Return a zero-argument callable giving the current loss as a plain float.

    Each call rebuilds the whole graph from the parameter's current values.
    """

    def loss_fn():
        loss = squared_error_loss(model, xs, ys)
        return loss.data

    return loss_fn


def numerical_gradient(loss_fn, param, h=1e-5):
    """Central-difference estimate of d(loss) / d(param).

    loss_fn : zero-argument callable returning a float.
    param   : the Value whose .data is perturbed.
    returns : float.
    """

    orig = param.data
    try:
        # computing loss for p + h
        param.data = orig + h
        loss_plus = loss_fn()
        # computing loss for p - h
        param.data = orig - h
        loss_minus = loss_fn()
        return (loss_plus - loss_minus) / (2 * h)
    finally:
        # restore param
        param.data = orig


def compare_gradients(model, xs, ys, h=1e-5):
    """One backward pass, then a finite-difference estimate for every parameter.

    The returned dict contains
        - analytic and numerical gradient pairs in parameter order
        - worst absolute difference across all parameters
        - worst relative error and count (valid_grads) for parameters
          whose analytic gradient magnitude exceeds FD_FLOOR
        - the h used and the parameter count
    """

    model.zero_grad()
    loss = squared_error_loss(model, xs, ys)
    loss.backward()
    params = model.parameters()
    loss_fn = make_loss_fn(model, xs, ys)
    worst_abs_diff, worst_rel_error = 0.0, 0.0
    worst_abs_at = (0.0, 0.0)
    worst_rel_at = (0.0, 0.0)
    valid_grads = 0
    param_index = []

    for index, param in enumerate(params):
        grad = param.gradient
        ngrad = numerical_gradient(loss_fn, param, h)
        param_index.append((grad, ngrad))
        diff = abs(ngrad - grad)
        if diff > worst_abs_diff:
            worst_abs_diff = diff
            worst_abs_at = (grad, index)

        if abs(grad) > FD_FLOOR:
            valid_grads += 1
            rel = abs(diff / grad)
            if rel > worst_rel_error:
                worst_rel_error = rel
                worst_rel_at = (grad, index)

    return {
        "param_index": param_index,
        "worst_abs_diff": worst_abs_diff,
        "worst_rel_error": worst_rel_error,
        "worst_abs_at": worst_abs_at,
        "worst_rel_at": worst_rel_at,
        "valid_grads": valid_grads,
        "total_params": len(params),
        "h": h,
    }
