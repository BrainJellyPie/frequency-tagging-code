"""Competing methods for individual effects that are computed directly on the multilayer perceptrons (binary classification).

Every function returns a matrix (examples x outputs) with the estimated change of an output when an example is added.
"""
import numpy as np

DAMPING = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def jacobian(net, th, X):
    """Gradient of the logit with respect to all parameters for every row of X, and the logits."""
    X = np.asarray(X, float)
    h, weights, o = [X], [], 0
    for l, (a, b) in enumerate(zip(net.sizes[:-1], net.sizes[1:])):
        W, c = th[o:o + a * b].reshape(a, b).astype(float), th[o + a * b:o + (a + 1) * b].astype(float)
        o += (a + 1) * b
        z = h[-1] @ W + c
        h.append(z if l == net.layers - 1 else np.tanh(z) if net.activation == 0 else np.maximum(z, 0))
        weights.append(W)
    d, G = np.ones((len(X), 1)), []
    for l in range(net.layers - 1, -1, -1):
        G.append(np.concatenate([(h[l][:, :, None] * d[:, None, :]).reshape(len(X), -1), d], 1))
        if l:
            d = (d @ weights[l].T) * ((1 - h[l] ** 2) if net.activation == 0 else (h[l] > 0))
    return np.concatenate(G[::-1], 1), h[-1][:, 0]


# ------------------------------------------------------------------ gradient methods
def influence(net, X, w=1.0, damping=DAMPING, th=None):
    """Influence functions with the Gauss-Newton matrix at the solution for constant weights w, for several values of the damping."""
    th = net.train(w) if th is None else th
    J, f = jacobian(net, th, net.X)
    JX, _ = jacobian(net, th, X)
    p = sigmoid(f)
    H = (J * (w * p * (1 - p))[:, None]).T @ J / net.n
    g = J * (net.y - p)[:, None]
    if len(damping) == 1:
        return {damping[0]: g @ np.linalg.solve(H + (net.weight_decay + damping[0]) * np.eye(len(H)), JX.T) / net.n}
    ev, U = np.linalg.eigh(H)
    ev = np.maximum(ev, 0) + net.weight_decay
    L, R = g @ U, U.T @ JX.T
    return {d: (L / (ev + d)) @ R / net.n for d in damping}


def averaged_influence(net, X, fraction, seed, damping, counts=(40,)):
    """Mean of the influence functions over the first `count` networks, each trained on a random subset with the given fraction of the
    examples. Returns {count: {damping: matrix}}."""
    r = np.random.default_rng(seed + 41)
    total, out = {d: 0 for d in damping}, {}
    for b in range(1, max(counts) + 1):
        th = net.train((r.permutation(net.n) < int(round(fraction * net.n))).astype(np.float32))
        for d, v in influence(net, X, fraction, damping, th).items():
            total[d] = total[d] + v
        if b in counts:
            out[b] = {d: v / b for d, v in total.items()}
    return out


def source(net, X, segments=3):
    """SOURCE (Bae et al., 2024) with the full Gauss-Newton matrix in each segment of the training."""
    rate = net.step_size / (1 - net.momentum)
    K = net.steps // segments
    th, parts = net.start.copy(), []
    for _ in range(segments):
        th = net.train(start=th, steps=K)
        J, f = jacobian(net, th, net.X)
        p = sigmoid(f)
        H = (J * (p * (1 - p))[:, None]).T @ J / net.n + net.weight_decay * np.eye(J.shape[1])
        ev, U = np.linalg.eigh(H)
        parts.append((np.maximum(ev, 1e-8), U, J * (net.y - p)[:, None]))
    out, v = 0, jacobian(net, th, X)[0].T
    for ev, U, G in parts[::-1]:
        q = U.T @ v
        out = out + (G @ U) @ (((1 - np.exp(-rate * K * ev)) / ev)[:, None] * q) / net.n
        v = U @ (np.exp(-rate * K * ev)[:, None] * q)
    return out


def final_output_derivative(net, X, h=0.05):
    """Derivative of the final outputs with respect to the weight of every example, the target of MAGIC, by central differences."""
    out = np.zeros((net.n, len(X)))
    for i in range(net.n):
        values = []
        for s in (1, -1):
            w = np.ones(net.n, np.float32)
            w[i] += s * h
            values.append(net.out(net.train(w), X).ravel())
        out[i] = (values[0] - values[1]) / (2 * h)
    return out


# ------------------------------------------------------------------ methods based on networks trained on subsets
def train_subsets(net, X, m, rng, fraction=0.5):
    """m random subsets with the given fraction of the examples, and the outputs of the networks trained on the subsets."""
    M = np.stack([rng.permutation(net.n) < int(round(fraction * net.n)) for _ in range(m)])
    return M, np.stack([net.out(net.train(k.astype(np.float32)), X).ravel() for k in M])


def leave_one_out(net, X):
    complete = net.out(net.train(), X).ravel()
    out = np.zeros((net.n, len(X)))
    for i in range(net.n):
        w = np.ones(net.n, np.float32)
        w[i] = 0
        out[i] = complete - net.out(net.train(w), X).ravel()
    return out


def banzhaf(M, Y):
    """Data Banzhaf: difference between the mean outputs with and without every example."""
    k = M.sum(0)[:, None]
    return M.T.astype(float) @ Y / np.maximum(k, 1) - (~M).T.astype(float) @ Y / np.maximum(len(M) - k, 1)


def datamodel_ridge(M, Y, ridge):
    """Ridge regression of the outputs on the presence of the examples. `ridge` multiplies the mean diagonal element of the kernel matrix."""
    Z = M - M.mean(0)
    G = Z @ Z.T
    return Z.T @ np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), Y - Y.mean(0))


def datamodel_lasso(M, Y, lasso):
    """Lasso regression. `lasso` multiplies the smallest penalty for which all coefficients are zero."""
    from sklearn.linear_model import Lasso
    Z = (M - 0.5) * 2.0
    out = np.zeros((M.shape[1], Y.shape[1]))
    for j in range(Y.shape[1]):
        y = Y[:, j] - Y[:, j].mean()
        out[:, j] = Lasso(alpha=lasso * np.abs(Z.T @ y).max() / len(y), max_iter=2000).fit(Z, y).coef_
    return out


def data_shapley(net, X, networks, rng, blocks=10):
    """Data Shapley from random orders, in which the examples are added in blocks."""
    n = net.n
    S, trained = np.zeros((n, len(X))), 0
    while trained + blocks <= max(networks, blocks):
        order = rng.permutation(n)
        previous = np.zeros(len(X))
        for b in np.array_split(np.arange(n), blocks):
            w = np.zeros(n, np.float32)
            w[order[:b[-1] + 1]] = 1
            v = net.out(net.train(w), X).ravel()
            trained += 1
            S[order[b]] += (v - previous) / len(b)
            previous = v
    return S


def complementary_pairs(net, X, networks, rng):
    """Difference of means from subsets that are trained together with their complements."""
    M, Y = train_subsets(net, X, networks // 2, rng)
    C = np.stack([net.out(net.train((~k).astype(np.float32)), X).ravel() for k in M])
    return banzhaf(np.r_[M, ~M], np.r_[Y, C])


def knn_shapley(net, X, neighbors=10):
    """Shapley values of a nearest-neighbor classifier for the class with label 1."""
    A, y, n = net.X.astype(float), net.y, net.n
    D = (X ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * X @ A.T
    S = np.zeros((n, len(X)))
    for e in range(len(X)):
        o = np.argsort(D[e])
        m = 2 * y[o] - 1
        v = np.zeros(n)
        v[-1] = m[-1] / n
        i = np.arange(n - 1)
        step = (m[:-1] - m[1:]) / neighbors * np.minimum(neighbors, i + 1) / (i + 1)
        v[:-1] = v[-1] + np.cumsum(step[::-1])[::-1]
        S[o, e] = v
    return S
