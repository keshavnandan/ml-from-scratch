from micrograd.engine import Value
import random


class Neuron:
    def __init__(self, nin, rng=None):
        self.nin = nin
        if rng is None:
            rng = random  # preserve the fallback to shared module generator
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(rng.uniform(-1, 1))

    def __call__(self, x):
        out = sum([wi * xi for (wi, xi) in zip(self.w, x, strict=True)], self.b)
        return out.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, rng=None):
        self.nout = nout
        self.neurons = [Neuron(nin, rng) for _ in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts, rng=None):
        assert nouts and nouts[-1] == 1, "MLP must end in a single output neuron"
        self.nin = nin
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i - 1], sizes[i], rng) for i in range(1, len(sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)

        return x[0]

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.gradient = 0.0
