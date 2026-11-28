from graphviz import Digraph


def _trace(root):
    nodes, edges, stack = set(), set(), [root]
    while stack:
        v = stack.pop()
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                stack.append(child)
    return nodes, edges


def draw_graph(root, labels=None):
    labels = labels or {}
    dot = Digraph(graph_attr={"rankdir": "LR"}, node_attr={"fontname": "monospace"})

    nodes, edges = _trace(root)
    for v in nodes:
        uid = str(id(v))
        name = f"{labels[v]} | " if v in labels else ""
        dot.node(uid, f"{{ {name}data {v.data:.4f} | grad {v.grad:.4f} }}", shape="record")
        if v._op:
            dot.node(uid + v._op, v._op)
            dot.edge(uid + v._op, uid)
    for a, b in edges:
        dot.edge(str(id(a)), str(id(b)) + b._op)

    return dot


def draw_mlp(model, x=None):
    dot = Digraph(
        graph_attr={"rankdir": "LR", "splines": "line", "ranksep": "1.5"},
        node_attr={"shape": "circle", "fixedsize": "true", "width": "0.6", "fontname": "monospace"},
        edge_attr={"arrowhead": "none"},
    )

    sizes = [len(model.layers[0].neurons[0].w)] + [len(layer.neurons) for layer in model.layers]
    values = None
    if x is not None:
        values, out = [list(x)], list(x)
        for layer in model.layers:
            out = layer(out)
            out = out if isinstance(out, list) else [out]
            values.append([v.data for v in out])

    for i, size in enumerate(sizes):
        column = Digraph(graph_attr={"rank": "same"})
        for j in range(size):
            column.node(f"{i}_{j}", f"{values[i][j]:.2f}" if values else "")
        dot.subgraph(column)

    for i, layer in enumerate(model.layers):
        for j, neuron in enumerate(layer.neurons):
            for k in range(len(neuron.w)):
                dot.edge(f"{i}_{k}", f"{i + 1}_{j}")

    return dot
