def train(model, xs, ys, steps, learning_rate):
    """Return the list of loss values, one per step."""

    loss_vals = []
    for _ in range(steps):
        # forward pass
        loss = squared_error_loss(model, xs, ys)
        loss_vals.append(loss.data)
        model.zero_grad()

        # backward pass
        loss.backward()
        for p in model.parameters():
            p.data -= learning_rate * p.gradient

    return loss_vals


def squared_error_loss(model, xs, ys):
    "Return the squared error loss after evaluating model on xs and comparing with ys"

    ypred = [model(x) for x in xs]
    sq = [(ysi - ygt) ** 2 for ysi, ygt in zip(ypred, ys)]
    loss = sum(sq)
    return loss
