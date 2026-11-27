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

## Setup

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/x0georgiev/tsarigrad.git
cd tsarigrad
uv sync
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

### A single neuron

```python
from tsarigrad import Value

x1, x2 = Value(2.0), Value(0.0)    # inputs
w1, w2 = Value(-3.0), Value(1.0)   # weights
bias = Value(6.8813735870195432)

out = (x1 * w1 + x2 * w2 + bias).tanh()
out.backward()

print(out.data)  # 0.7071...
print(w1.grad)   # 1.0
print(w2.grad)   # 0.0
print(x1.grad)   # -1.5
```

## License

MIT, see [LICENSE](LICENSE).
