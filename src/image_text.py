"""Convolutional networks for images and attention networks for text (PyTorch), with ordinary and tagged training, and the data."""
import io
import os
import re
import urllib.request
import zipfile
from collections import Counter

import numpy as np
import torch
from torch import nn

from datasets import DATA, download

torch.set_num_threads(1)
NAMES = ("mnist", "fashion", "sms", "youtube")
KIND = dict(mnist="images", fashion="images", sms="text", youtube="text")
STEPS = dict(images=64000, text=60000)                             # steps of tagged training
DRIFT = (0.02, 0.05, 0.1, 0.2)                                     # time constants of the slow drift in units of T


class ConvolutionalNetwork(nn.Module):
    def __init__(self, filters=(8, 16), classes=10, side=14):
        super().__init__()
        self.c1 = nn.Conv2d(1, filters[0], 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(filters[0], filters[1], 3, stride=2, padding=1)
        s = ((side + 1) // 2 + 1) // 2
        self.head = nn.Linear(filters[1] * s * s, classes)

    def forward(self, x):
        return self.head(torch.relu(self.c2(torch.relu(self.c1(x)))).flatten(1))


class AttentionNetwork(nn.Module):
    """One self-attention layer and one feed-forward layer with residual connections, mean pooling over the words and a linear layer.
    The last channel of the input marks the positions that hold a word."""

    def __init__(self, d=16, classes=1):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.f1, self.f2, self.head = nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.Linear(d, classes)
        self.d = d

    def forward(self, x):
        z, m = x[..., :self.d], x[..., self.d:]
        a = self.q(z) @ self.k(z).transpose(-1, -2) / self.d ** 0.5
        a = torch.softmax(a.masked_fill(m.transpose(-1, -2) < 0.5, -1e4), -1)
        h = z + a @ self.v(z)
        h = h + self.f2(torch.tanh(self.f1(h)))
        return self.head((h * m).sum(-2) / m.sum(-2).clamp_min(1))


class TorchNetwork:
    """Training with the interface of networks.Network. The parameters are state dictionaries."""

    def __init__(self, make, X, y, classes, steps, step_size=0.1, momentum=0.9, weight_decay=2e-3, seed=0):
        self.make, self.classes, self.steps = make, classes, steps
        self.step_size, self.momentum, self.weight_decay = step_size, momentum, weight_decay
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.tensor(np.asarray(y), dtype=torch.float32 if classes == 1 else torch.long)
        self.n = len(self.X)
        self.start = self.initial(seed)

    def initial(self, seed):
        torch.manual_seed(seed)
        return {k: v.detach().clone() for k, v in self.make().state_dict().items()}

    def model(self, state):
        m = self.make()
        m.load_state_dict(state)
        return m

    def _losses(self, o, y):
        if self.classes == 1:
            return nn.functional.binary_cross_entropy_with_logits(o.squeeze(-1), y, reduction="none")
        return nn.functional.cross_entropy(o, y, reduction="none")

    def _descend(self, state, steps, weights, X, y, observe=None):
        m = self.model(state)
        P = list(m.parameters())
        V = [torch.zeros_like(p) for p in P]
        for t in range(steps):
            if observe is not None:
                observe(t, m)
            L = (weights(t) * self._losses(m(X), y)).sum() / self.n
            G = torch.autograd.grad(L, P)
            with torch.no_grad():
                g = [a + self.weight_decay * p for a, p in zip(G, P)]
                torch._foreach_mul_(V, self.momentum)
                torch._foreach_add_(V, g, alpha=-self.step_size)
                torch._foreach_add_(P, V)
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    def train(self, w=None, steps=None, start=None, seed=None):
        state = start if start is not None else self.start if seed is None else self.initial(seed)
        w = np.ones(self.n, np.float32) if w is None else np.asarray(w, np.float32)
        k = np.flatnonzero(w)
        W = torch.tensor(w[k])
        return self._descend(state, steps or self.steps, lambda t: W, self.X[k], self.y[k])

    def largest_eigenvalue(self, state, w=0.5, iterations=20):
        """Largest eigenvalue of the Hessian of the objective for constant weights w, by power iteration."""
        m = self.model(state)
        P = list(m.parameters())
        torch.manual_seed(0)
        L = (w * self._losses(m(self.X), self.y)).sum() / self.n
        G = torch.autograd.grad(L, P, create_graph=True)
        v, value = [torch.randn_like(p) for p in P], 1.0
        for _ in range(iterations):
            norm = torch.sqrt(sum((a ** 2).sum() for a in v))
            v = [a / norm for a in v]
            u = torch.autograd.grad(sum((g * a).sum() for g, a in zip(G, v)), P, retain_graph=True)
            u = [a.detach() + self.weight_decay * b for a, b in zip(u, v)]
            value = float(torch.sqrt(sum((a ** 2).sum() for a in u)))
            v = u
        return value

    def out(self, state, X):
        with torch.no_grad():
            return self.model(state)(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy()

    def tagged(self, X, cycles, phases, T, stride, startup, start, base=0.5, depth=1.0):
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        omega, phi, Z = torch.tensor(2 * np.pi * cycles / T, dtype=torch.float64), torch.tensor(phases, dtype=torch.float64), []

        def weights(t):
            return (base * (1 + depth * torch.cos(omega * (t - startup) + phi))).float()

        def observe(t, m):
            if t >= startup and (t - startup) % stride == 0:
                with torch.no_grad():
                    Z.append(m(X).numpy().copy())
        self._descend(start, T + startup, weights, self.X, self.y, observe)
        return np.stack(Z)


def margin(o, y, classes):
    """Logit for two classes, otherwise the margin of the correct class."""
    if classes == 1:
        return o[..., 0]
    k = np.eye(classes, dtype=bool)[np.asarray(y, int)]
    a = np.where(k, o, 0).sum(-1)
    q = np.where(k, -np.inf, o)
    m = q.max(-1, keepdims=True)
    return a - (m[..., 0] + np.log(np.exp(q - m).sum(-1)))


def images(openml_id):
    """Images with 14 x 14 pixels, standardized, and the labels."""
    frame, _ = download(openml_id)
    y = frame[frame.columns[-1]].astype(int).to_numpy()
    X = frame[frame.columns[:-1]].to_numpy(np.float32).reshape(len(frame), 28, 28) / 255
    X = X.reshape(len(frame), 14, 2, 14, 2).mean((2, 4))
    return ((X - X.mean()) / X.std())[:, None], y


def messages(name, d=16, words=24):
    """Messages as sequences of word vectors, and the labels. The word vectors come from a singular value decomposition of the positive
    pointwise mutual information of neighboring words."""
    file = {"sms": "228/sms+spam+collection", "youtube": "380/youtube+spam+collection"}[name]
    path = f"{DATA}/{name}.zip"
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        with open(path, "wb") as f:
            f.write(urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{file}.zip", timeout=120).read())
    z = zipfile.ZipFile(path)
    if name == "sms":
        rows = [r.split("\t", 1) for r in z.read("SMSSpamCollection").decode("utf8").splitlines() if "\t" in r]
        S, y = [r[1] for r in rows], np.array([r[0] == "spam" for r in rows], float)
    else:
        import pandas as pd
        parts = [pd.read_csv(io.BytesIO(z.read(f))) for f in sorted(z.namelist()) if f.endswith(".csv") and "MACOSX" not in f]
        frame = pd.concat(parts)
        S, y = frame["CONTENT"].astype(str).tolist(), frame["CLASS"].to_numpy(float)
    seen, keep = set(), []                                         # repeated messages are removed
    for i, s in enumerate(S):
        k = re.sub(r"\W+", " ", s.lower()).strip()
        if k and k not in seen:
            seen.add(k)
            keep.append(i)
    S, y = [S[i] for i in keep], y[keep]
    split = [re.findall(r"[a-z']+|\d+|[^\w\s]", re.sub(r"\d", "0", s.lower().replace("\ufeff", ""))) for s in S]
    counts = Counter(t for s in split for t in s)
    index = {w: i for i, (w, c) in enumerate(counts.most_common(2500)) if c >= 3}
    ids = [[index[t] for t in s if t in index] for s in split]
    path = f"{DATA}/{name}_vectors.npz"                            # stored, because the signs of singular vectors depend on the numerical library
    if not os.path.exists(path):
        from scipy.sparse.linalg import svds
        V = len(index)
        M = np.zeros((V, V), np.float32)
        for s in ids:
            for i, a in enumerate(s):
                for b in s[max(0, i - 4):i]:
                    M[a, b] += 1
                    M[b, a] += 1
        p = M.sum(1) + 1e-6
        P = np.maximum(np.log(np.maximum(M, 1e-12) * M.sum() / (p[:, None] * p[None])), 0)
        U, s, _ = svds(P.astype(np.float64), k=d, random_state=0)
        U = U * np.sign(U[np.abs(U).argmax(0), np.arange(d)])
        W = U * np.sqrt(s)
        np.savez_compressed(path, W=W / W.std())
    W = np.load(path)["W"]
    X = np.zeros((len(ids), words, d + 1), np.float32)
    for i, s in enumerate(ids):
        s = s[:words] or [0]
        X[i, :len(s), :d] = W[s]
        X[i, :len(s), d] = 1
    return X, y


def problem(name, seed, n_test=60):
    """Random sample of a dataset: a network with its training examples, the test inputs and the test labels."""
    r = np.random.default_rng(seed * 1000 + sum(map(ord, name)))
    if KIND[name] == "images":
        X, y = images(dict(mnist=554, fashion=40996)[name])
        p, n = r.permutation(len(X)), 500
        net = TorchNetwork(ConvolutionalNetwork, X[p[:n]], y[p[:n]], 10, steps=800, seed=seed)
    else:
        X, y = messages(name)
        spam, other = r.permutation(np.flatnonzero(y == 1)), r.permutation(np.flatnonzero(y == 0))
        k = min(len(spam), len(other))
        p, n = r.permutation(np.r_[spam[:k], other[:k]]), 400
        net = TorchNetwork(AttentionNetwork, X[p[:n]], y[p[:n]], 1, steps=1000, seed=seed)
    test = p[n:n + n_test]
    return net, X[test], y[test]
