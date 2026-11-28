import math

import pytest

from tsarigrad import Value, softmax


def numerical_grad(f, x, h=1e-6):
    """Estimate df/dx by nudging x a tiny bit in both directions."""
    return (f(x + h) - f(x - h)) / (2 * h)


def test_readme_basic_gradients():
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b + a**2
    c.backward()

    assert c.data == -2.0
    assert a.grad == 1.0  # dc/da = b + 2a
    assert b.grad == 2.0  # dc/db = a


def test_readme_neuron_by_hand():
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    bias = Value(6.8813735870195432)

    out = (x1 * w1 + x2 * w2 + bias).tanh()
    out.backward()

    assert out.data == pytest.approx(math.sqrt(2) / 2)
    assert w1.grad == pytest.approx(1.0)
    assert w2.grad == 0.0
    assert x1.grad == pytest.approx(-1.5)


@pytest.mark.parametrize(
    ("x", "f"),
    [
        (1.5, lambda v: v + 3),
        (1.5, lambda v: 3 - v),
        (1.5, lambda v: v * v * 2),
        (1.5, lambda v: v / 4),
        (1.5, lambda v: 4 / v),
        (1.5, lambda v: v**3),
        (1.5, lambda v: -v),
        (0.7, lambda v: v.tanh()),
        (-0.7, lambda v: v.tanh()),
        (0.3, lambda v: v.sigmoid()),
        (-5.0, lambda v: v.sigmoid()),
        (0.5, lambda v: v.exp()),
        (2.0, lambda v: v.log()),
        (2.0, lambda v: v.relu()),
        (-2.0, lambda v: v.relu()),
    ],
)
def test_grad_matches_numerical(x, f):
    v = Value(x)
    out = f(v)
    out.backward()

    expected = numerical_grad(lambda t: f(Value(t)).data, x)
    assert v.grad == pytest.approx(expected, rel=1e-5, abs=1e-8)


def test_reused_value_accumulates_grad():
    a = Value(3.0)
    b = a + a  # a feeds two inputs, so its gradient adds up
    b.backward()
    assert a.grad == 2.0


def test_sigmoid_stable_for_large_inputs():
    assert Value(1000.0).sigmoid().data == 1.0
    assert Value(-1000.0).sigmoid().data == 0.0


def test_softmax_sums_to_one():
    probs = softmax([Value(2.0), Value(1.0), Value(0.1)])
    assert sum(p.data for p in probs) == pytest.approx(1.0)
    assert [round(p.data, 3) for p in probs] == [0.659, 0.242, 0.099]


def test_softmax_accepts_plain_numbers_and_large_inputs():
    probs = softmax([1000.0, 1000.0])
    assert [p.data for p in probs] == pytest.approx([0.5, 0.5])


def test_softmax_cross_entropy_gradient():
    # For -log(softmax(scores)[k]) the gradient is probs minus 1 at index k.
    scores = [Value(2.0), Value(1.0), Value(0.1)]
    probs = softmax(scores)
    loss = -probs[0].log()
    loss.backward()

    expected = [p.data - (1 if i == 0 else 0) for i, p in enumerate(probs)]
    assert [s.grad for s in scores] == pytest.approx(expected)
