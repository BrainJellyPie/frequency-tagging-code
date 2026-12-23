"""Interactions between groups of training examples: reference values from training on all subsets, read-outs of frequency tagging and
competing estimators."""
import os
import subprocess
import sys
import tempfile

import numpy as np

from tagging import group_tags, spectrum, stable_training

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.environ.get("PACKAGES_PYTHON", "python3")
PACKAGE = ("SHAP-IQ", "SVARM-IQ", "Faithful Banzhaf", "KernelSHAP-IQ", "Faithful Shapley", "ProxySPEX", "ProxySHAP")


def pairs(K):
    return [(i, j) for i in range(K) for j in range(i)]


def groups(X, y, K, rng):
    """K groups of similar examples: k-means clustering of the inputs and the label with starting centers from k-means++ and a limit on the
    size of a group."""
    Z = np.c_[X, 1.5 * y[:, None]]
    c = [rng.integers(len(Z))]
    for _ in range(K - 1):
        d = np.min(((Z[:, None] - Z[c][None]) ** 2).sum(-1), 1)
        c.append(rng.choice(len(Z), p=d / d.sum()))
    C, limit = Z[c], int(np.ceil(len(Z) / K * 1.3))
    for _ in range(5):
        D = ((Z[:, None] - C[None]) ** 2).sum(-1)
        g, size = np.full(len(Z), -1), np.zeros(K, int)
        for i in np.argsort(np.sort(D, 1)[:, 0] - np.sort(D, 1)[:, 1]):
            for k in np.argsort(D[i]):
                if size[k] < limit:
                    g[i] = k
                    size[k] += 1
                    break
        C = np.stack([Z[g == k].mean(0) if (g == k).any() else C[k] for k in range(K)])
    return g


def train_all_subsets(net, X, g, K):
    """Outputs of the networks trained on each of the 2^K subsets of the groups."""
    M = ((np.arange(2 ** K)[:, None] >> np.arange(K)) & 1).astype(bool)
    return M, np.stack([net.out(net.train(m[g].astype(np.float32)), X).ravel() for m in M])


def reference(M, Y):
    """Banzhaf values, Banzhaf interaction indices of all pairs, and the fraction of the variance over the subsets due to joint effects."""
    s = np.where(M, 1.0, -1.0)
    single = 2 * s.T @ Y / len(M)
    double = np.stack([4 * (s[:, i] * s[:, j]) @ Y / len(M) for i, j in pairs(M.shape[1])])
    return single, double, 1 - (single ** 2 / 4).sum(0) / Y.var(0)


def tagged_interactions(net, X, g, K, total, repetitions, rng, stride=5):
    """Read-outs of the individual effects and of the interactions, averaged over repetitions with `total` steps in all, and the even share."""
    P, tags = pairs(K), group_tags(K)
    individual, joint, share = 0, 0, None
    T = int(total / repetitions / 1.05)
    stride = max(1, min(stride, T // (8 * tags.max())))
    T -= T % stride
    start = net.train(0.5)
    settings = net.step_size, net.momentum
    net.step_size, net.momentum = 2.0 / net.largest_eigenvalue(net.train(1.0), 1.0), 0.8
    for r in range(repetitions):
        c, phi = rng.permutation(tags), rng.uniform(0, 2 * np.pi, K)
        train = lambda: net.tagged(X, c[g], phi[g], T, stride=stride, startup=T // 20, start=start)
        F = spectrum(stable_training(net, train, net.out(start, X))[0])
        individual = individual + (F[c] * np.exp(-1j * phi)[:, None]).real * 2 / repetitions
        J = np.zeros((len(P), F.shape[1]))
        for q, (a, b) in enumerate(P):
            d = c[a] - c[b]
            above = F[c[a] + c[b]] * np.exp(-1j * (phi[a] + phi[b]))
            below = F[abs(d)] * np.exp(-1j * np.sign(d) * (phi[a] - phi[b]))
            J[q] = (above.real + below.real) * 4
        joint = joint + J / repetitions
        if r == 0:
            odd, even = np.arange(1, 2 * tags.max(), 2), np.setdiff1d(np.arange(2, 2 * tags.max(), 2), 2 * tags)       # without second harmonics
            e, o = (np.abs(F[even]) ** 2).sum(0), (np.abs(F[odd]) ** 2).sum(0)
            share = e / (e + o)
    net.step_size, net.momentum = settings
    return individual, joint, share


# ------------------------------------------------------------------ competing estimators
def random_subsets(M, Y, networks, rng):
    k = rng.choice(len(M), networks, replace=False)
    s = np.where(M[k], 1.0, -1.0)
    return s, np.stack([s[:, i] * s[:, j] for i, j in pairs(M.shape[1])], 1), Y[k] - Y[k].mean(0)


def uniform_sampling(M, Y, networks, rng):
    _, Q, y = random_subsets(M, Y, networks, rng)
    return 4 * Q.T @ y / networks


def quadratic_datamodel(M, Y, networks, rng, ridge, scale):
    """Ridge regression on the presence of groups and of pairs of groups. `scale` multiplies the features of the pairs."""
    s, Q, y = random_subsets(M, Y, networks, rng)
    D = np.concatenate([s, scale * Q], 1)
    G = D @ D.T
    return 4 * scale ** 2 * Q.T @ np.linalg.solve(G + ridge * np.trace(G) / networks * np.eye(networks), y)


def mixed_difference(M, Y):
    """Outputs for the complete data, without either group and without both groups."""
    K = M.shape[1]
    f = 2 ** K - 1
    return np.stack([Y[f] - Y[f - (1 << i)] - Y[f - (1 << j)] + Y[f - (1 << i) - (1 << j)] for i, j in pairs(K)])


def second_derivative(net, X, g, K, h=0.05):
    """Mixed second derivative of the outputs with respect to the weights of two groups at weights of one half."""
    known = {}

    def f(w):
        t = tuple(np.round(w, 4))
        if t not in known:
            known[t] = net.out(net.train(np.asarray(w, np.float32)[g]), X).ravel()
        return known[t]
    o, I = np.full(K, 0.5), np.eye(K) * h
    return np.stack([(f(o + I[i] + I[j]) - f(o + I[i] - I[j]) - f(o - I[i] + I[j]) + f(o - I[i] - I[j])) / (4 * h * h) for i, j in pairs(K)])


def package_estimators(Y, K, networks, seed, names=PACKAGE):
    """Estimators of the package shapiq, which runs in the environment of requirements_packages.txt."""
    with tempfile.TemporaryDirectory() as d:
        np.savez(f"{d}/in.npz", Y=Y, K=K, networks=networks, seed=seed, names=np.array(names))
        r = subprocess.run([PYTHON, f"{HERE}/interactions.py", f"{d}/in.npz", f"{d}/out.npz"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": HERE})
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        out = np.load(f"{d}/out.npz")
        return {str(k): np.nan_to_num(v) for k, v in zip(out["names"], out["J"])}


def _shapiq(source, destination):
    import warnings
    warnings.filterwarnings("ignore")
    from shapiq import approximator as A
    z = np.load(source)
    Y, K, networks, seed = z["Y"], int(z["K"]), int(z["networks"]), int(z["seed"])
    make = {"SHAP-IQ": lambda s: A.SHAPIQ(K, 2, "BII", random_state=s),
            "SVARM-IQ": lambda s: A.SVARMIQ(K, 2, "BII", random_state=s),
            "Faithful Banzhaf": lambda s: A.RegressionFBII(K, 2, random_state=s),
            "KernelSHAP-IQ": lambda s: A.KernelSHAPIQ(K, 2, "SII", random_state=s),
            "Faithful Shapley": lambda s: A.RegressionFSII(K, 2, random_state=s),
            "ProxySPEX": lambda s: A.ProxySPEX(n=K, max_order=2, index="FBII", random_state=s),
            "ProxySHAP": lambda s: A.ProxySHAP(K, max_order=2, index="BII", random_state=s)}
    names, binary = [str(n) for n in z["names"]], 1 << np.arange(K)
    J = np.zeros((len(names), K * (K - 1) // 2, Y.shape[1]))
    for m, name in enumerate(names):
        for e in range(Y.shape[1]):
            value = lambda c, e=e: Y[(np.asarray(c, int) @ binary), e] - Y[0, e]
            v = make[name](seed * 1000 + e).approximate(networks, value)
            J[m, :, e] = [v[(j, i)] for i, j in pairs(K)]
    np.savez(destination, names=np.array(names), J=J)


# ------------------------------------------------------------------ agreement
def correlation(a, b):
    """Correlation over the pairs, averaged over the outputs."""
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.nanmean((a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-30)))


def overlap(a, b, k=5):
    """Fraction of the k largest magnitudes in b that are also among the k largest magnitudes in a, averaged over the outputs."""
    top = lambda v: set(np.argsort(-np.abs(v))[:k])
    return float(np.mean([len(top(a[:, e]) & top(b[:, e])) / k for e in range(b.shape[1])]))


if __name__ == "__main__":
    _shapiq(sys.argv[1], sys.argv[2])
