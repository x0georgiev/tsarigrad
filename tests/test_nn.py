import random

from tsarigrad import Value
from tsarigrad.nn import MLP, Layer, Neuron


def as_value(out: Value | list) -> Value:
    """Layers and MLPs with one output return a single Value."""
    assert isinstance(out, Value)
    return out


def as_list(out: Value | list) -> list[Value]:
    """Layers and MLPs with several outputs return a list of Values."""
    assert isinstance(out, list)
    return out


def test_neuron_parameters_and_relu():
    n = Neuron(3)
    assert len(n.parameters()) == 4  # 3 weights + 1 bias

    n.w = [Value(-1.0), Value(-1.0), Value(-1.0)]
    assert n([1.0, 1.0, 1.0]).data == 0.0  # ReLU clips negative sums


def test_linear_neuron_keeps_negative_output():
    n = Neuron(2, nonlin=False)
    n.w = [Value(-1.0), Value(-2.0)]
    assert n([1.0, 1.0]).data == -3.0


def test_layer_output_shape():
    assert isinstance(Layer(3, 1)([1.0, 2.0, 3.0]), Value)
    assert len(as_list(Layer(3, 4)([1.0, 2.0, 3.0]))) == 4


def test_mlp_parameter_count():
    model = MLP(3, [4, 4, 1])
    # Each neuron has one weight per input plus a bias: 16 + 20 + 5.
    assert len(model.parameters()) == 41


def test_mlp_last_layer_is_linear():
    model = MLP(3, [4, 4, 1])
    assert all(n.nonlin for n in model.layers[0].neurons)
    assert not any(n.nonlin for n in model.layers[-1].neurons)


def test_zero_grad():
    model = MLP(2, [3, 1])
    as_value(model([1.0, -1.0])).backward()
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())


def test_training_reduces_loss():
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]

    def loss_fn() -> Value:
        errors = ((as_value(model(x)) - y) ** 2 for x, y in zip(xs, ys, strict=True))
        return sum(errors, Value(0.0))

    first = loss_fn().data
    for _ in range(200):
        loss = loss_fn()
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.01 * p.grad

    assert loss_fn().data < first
    assert loss_fn().data < 0.01
