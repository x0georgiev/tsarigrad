# tsarigrad

<p>
  <img src="assets/tsarigrad.svg" alt="tsarigrad logo" width="400">
</p>

Scalar-valued autograd engine and neural network library

`Value` wraps a single number, records the operations applied to it, and
computes gradients with reverse-mode autodiff (backpropagation) when you call
`backward()`.

Supported operations: `+`, `-`, `*`, `/` (with plain numbers on either side),
`**` (int/float exponent), unary `-`, `tanh()`, `relu()`, `sigmoid()`, `exp()`, `log()`.

`softmax(values)` turns a list of `Value`s (or numbers) into probabilities that
sum to 1, built from `exp()` and division so gradients flow through it. It
subtracts the largest input first so `exp()` cannot overflow.

`tsarigrad.nn` builds neural networks on top of `Value`:

- `Neuron(nin, nonlin=True)`: weighted sum of `nin` inputs plus a bias,
  followed by ReLU (or linear when `nonlin=False`)
- `Layer(nin, nout)`: `nout` neurons sharing the same inputs; returns a single
  `Value` when `nout == 1`, otherwise a list
- `MLP(nin, nouts)`: stack of layers with ReLU on hidden layers and a linear
  output layer

Every module has `parameters()` (all trainable `Value`s) and `zero_grad()`.

`tsarigrad.viz` draws them with [Graphviz](https://graphviz.org/):

- `draw_graph(root, labels=None)`: the computation graph behind a `Value`,
  showing `data` and `grad` for every node; `labels` maps Values to names
- `draw_mlp(model, x=None)`: the layers of an `MLP`; when an input `x` is
  given, each neuron shows its value for that input

Both return a `graphviz.Digraph`, which renders inline in Jupyter or saves to a
file with `.render()`.

## Setup

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/x0georgiev/tsarigrad.git
cd tsarigrad
uv sync
```

The core library has no dependencies. Visualization is an optional extra that
also needs the Graphviz program:

```sh
brew install graphviz     # or: apt install graphviz
uv sync --extra viz       # or: pip install "tsarigrad[viz]"
```

## Examples

### Basic gradients

```python
from tsarigrad import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + a ** 2
c.backward()

print(c)               # Value(data=-2.0, grad=1.0)
print(a.grad, b.grad)  # 1.0 2.0   (dc/da = b + 2a, dc/db = a)
```

### A neuron by hand

```python
from tsarigrad import Value

x1, x2 = Value(2.0), Value(0.0)    # inputs
w1, w2 = Value(-3.0), Value(1.0)   # weights
bias = Value(6.8813735870195432)

out = (x1 * w1 + x2 * w2 + bias).tanh()
out.backward()

print(out.data)  # 0.7071...
print(w1.grad)   # ~1.0
print(w2.grad)   # 0.0
print(x1.grad)   # ~-1.5
```

This is the computation `tsarigrad.nn.Neuron` does for you, except that
`Neuron` uses ReLU and random weights, while this example uses `tanh` and
fixed weights.

### Softmax and cross-entropy

```python
from tsarigrad import Value, softmax

scores = [Value(2.0), Value(1.0), Value(0.1)]  # raw scores for 3 classes
probs = softmax(scores)
loss = -probs[0].log()  # cross-entropy when class 0 is the right answer
loss.backward()

print([round(p.data, 3) for p in probs])       # [0.659, 0.242, 0.099]
print([round(s.grad, 3) for s in scores])      # [-0.341, 0.242, 0.099]
```

The gradient pushes the correct class's score up and the others down.

### Training an MLP

```python
import random
from tsarigrad.nn import MLP

random.seed(0)
model = MLP(3, [4, 4, 1])  # 3 inputs, two hidden layers of 4, 1 output

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

for step in range(200):
    loss = sum((model(x) - y) ** 2 for x, y in zip(xs, ys))  # squared error
    model.zero_grad()
    loss.backward()
    for p in model.parameters():  # gradient descent
        p.data -= 0.01 * p.grad

print(loss.data)                          # ~0.0006
print([round(model(x).data, 2) for x in xs])  # [1.02, -1.0, -1.0, 0.98]
```

### Visualizing

Continuing from the MLP above:

```python
from tsarigrad.viz import draw_graph, draw_mlp

draw_mlp(model, xs[0]).render("mlp", directory="artifacts", format="svg", cleanup=True)

loss = (model(xs[0]) - ys[0]) ** 2
model.zero_grad()
loss.backward()
draw_graph(loss, labels={loss: "loss"}).render("graph", directory="artifacts", format="svg", cleanup=True)
```

This writes `artifacts/mlp.svg` and `artifacts/graph.svg`. Use `format="png"`
or `"pdf"` for other file types.

## Tests

```sh
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
