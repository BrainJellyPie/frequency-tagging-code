"""Frequency tagging: tags, spectrum, equalizer, read-outs and noise level.

The weight of example i is w_i(t) = 1/2 [1 + cos(2 pi c_i t / T + phi_i)]. All numbers of cycles c_i are odd, and the joint
effects of pairs therefore appear at even frequencies. Blank tags are odd frequencies without an example. They give the noise power.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def assign_tags(n, rng, blank=0.1):
    """Random assignment of n examples to odd numbers of cycles, with blank * n blank tags, one in every block of
    consecutive odd numbers. Returns the numbers of cycles, the phases and the blank frequencies."""
    m = int(round(n * blank))
    odd = 1 + 2 * np.arange(n + m)
    if m:
        edges = np.linspace(0, n + m, m + 1).astype(int)
        empty = np.array([rng.integers(a, z) for a, z in zip(edges[:-1], edges[1:])])
    else:
        empty = np.zeros(0, int)
    used = np.setdiff1d(np.arange(n + m), empty)
    return rng.permutation(odd[used]), rng.uniform(0, 2 * np.pi, n), odd[empty]


def group_tags(k):
    """Smallest odd numbers for which all pairwise sums, pairwise differences and second harmonics are distinct."""
    tags, used, c = [], set(), 1
    while len(tags) < k:
        new = {2 * c} | {c + a for a in tags} | {abs(c - a) for a in tags}
        if len(new) == 1 + 2 * len(tags) and not (new & used):
            tags.append(c)
            used |= new
        c += 2
    return np.array(tags)


def spectrum(Z):
    """Fourier coefficients of the outputs Z (times x outputs). A cosine with unit amplitude has modulus 1."""
    return np.fft.rfft(Z - Z.mean(0), axis=0) * 2 / len(Z)


def tones_with_drift(Z, bins, drift):
    """Complex tones at the given frequencies, fitted by least squares together with a constant and exp(-t / (tau T)) for tau in drift."""
    n = len(Z)
    t = np.arange(n) / n
    w = 2 * np.pi * np.outer(t, bins)
    k, m = 1 + len(drift), len(bins)
    D = np.concatenate([np.stack([np.ones(n)] + [np.exp(-t / tau) for tau in drift], 1), np.cos(w), np.sin(w)], 1)
    G = D.T @ D
    G[np.diag_indices(len(G))] += 1e-9 * n
    C = np.linalg.solve(G, D.T @ Z)
    return C[k:k + m] - 1j * C[k + m:]


def _powers(x, k):
    return np.stack([x ** j for j in range(k)], 1)


def _smooth_power(x, power, terms):
    """Polynomial fit to the logarithm of the power, corrected such that the mean ratio of measured to fitted power is one."""
    c = np.linalg.lstsq(_powers(x, terms), np.log(power + 1e-30), rcond=None)[0]
    correction = np.log(np.mean(power / np.exp(_powers(x, terms) @ c)))
    return lambda z: np.exp(_powers(z, terms) @ c + correction)


def response(A, cycles, blanks=None, F=None):
    """Total power, noise power, signal power and phase of the response as smooth functions of the frequency."""
    top = cycles.max()
    x = cycles / top
    if blanks is not None and len(blanks):
        fit = _smooth_power(blanks / top, (np.abs(F[blanks]) ** 2).mean(1), 3)
        noise_at = lambda z: fit(z / top)
    else:
        noise_at = lambda z: np.zeros(len(z))
    total = _smooth_power(x, (np.abs(A) ** 2).mean(1), 4)(x)
    noise = noise_at(cycles)
    signal = np.maximum(total - noise, 0.02 * total)
    # The phase lag maximizes the real part of the sum of the squared tones after rotation.
    s = (A ** 2).sum(1)
    best, first = -1, (0.0, 0.0)
    for a in np.linspace(-0.5, 8, 86):
        for b in (0.0, -0.5, -1.0, -2.0, -3.0):
            v = (s * np.exp(-2j * (a * x + b * x ** 2))).sum().real
            if v > best:
                best, first = v, (a, b)
    objective = lambda q: -(s * np.exp(-2j * (q[0] * x + q[1] * x ** 2 + q[2] * x ** 3))).sum().real / np.abs(s).sum()
    q = minimize(objective, [*first, 0.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=800)).x
    phase = q[0] * x + q[1] * x ** 2 + q[2] * x ** 3
    return dict(total=total, signal=signal, noise=noise, noise_at=noise_at, phase=phase, gain=np.sqrt(signal / signal.max()))


def read_out(Z, cycles, phases, blanks=None, drift=()):
    """Read-outs for the influence of every example on every output (examples x outputs)."""
    F = spectrum(Z)
    if len(drift):
        b = np.r_[cycles, blanks]
        F = F.copy()
        F[b] = tones_with_drift(Z, b, drift)
    A = F[cycles] * np.exp(-1j * phases)[:, None]
    r = response(A, cycles, blanks, F)
    a = (A * np.exp(-1j * r["phase"])[:, None]).real / r["gain"][:, None]
    return a * (r["signal"] / (r["signal"] + r["noise"] / 2))[:, None], r


def even_share(Z, cycles):
    """Power at even frequencies divided by the power at all frequencies up to the largest tag, for every output."""
    P = np.abs(spectrum(Z)[: cycles.max() + 2]) ** 2
    even, odd = P[2::2].sum(0), P[1::2].sum(0)
    return even / (even + odd)


def stable_training(net, train, start_outputs, limit=8):
    """Tagged training with the step size of the network. The step size is halved when the outputs diverge."""
    bound = 20 * (np.abs(start_outputs).max() + 1)
    for halved in range(limit):
        Z = train()
        if np.isfinite(Z).all() and np.abs(Z).max() < bound:
            break
        net.step_size /= 2
    return Z, halved


def tagged_influence(net, X, total, seed=0, blank=0.1, base=0.5, depth=1.0, stride=10, startup=0.05, own_step=False):
    """Tagged training with `total` steps and the read-outs for the outputs at X.

    The step size is 2 / (largest eigenvalue of the Hessian at the starting point) with momentum 0.8. With own_step=True,
    tagged training has the step size, momentum and optimizer of ordinary training."""
    rng = np.random.default_rng(seed)
    start = net.train(base, order_seed=seed + 1000)
    settings = net.step_size, net.momentum, net.optimizer
    if not own_step:
        net.step_size, net.momentum, net.optimizer = 2.0 / net.largest_eigenvalue(start, base), 0.8, 0
    try:
        cycles, phases, blanks = assign_tags(net.n, rng, blank)
        T = int(total / (1 + startup))
        s = max(1, min(stride, T // (4 * cycles.max())))                    # at least four observations per cycle of the fastest tag
        T -= T % s
        train = lambda: net.tagged(X, cycles, phases, T, base=base, depth=depth, startup=int(T * startup), stride=s, start=start, order_seed=seed)
        Z, halved = stable_training(net, train, net.out(start, X))
        a, r = read_out(Z, cycles, phases, blanks)
        record = dict(Z=Z, cycles=cycles, phases=phases, blanks=blanks, response=r, step_size=net.step_size, halved=halved,
                      noise_share=float(np.mean(r["noise"] / r["total"])), even_share=even_share(Z, cycles))
    finally:
        net.step_size, net.momentum, net.optimizer = settings
    return a, record


def lds(scores, subsets, outputs):
    """Linear datamodeling score: Spearman correlation over subsets between predicted and measured outputs, for every output."""
    P, Q = rankdata(subsets.astype(float) @ scores, axis=0), rankdata(outputs, axis=0)
    P, Q = P - P.mean(0), Q - Q.mean(0)
    return (P * Q).sum(0) / np.sqrt((P ** 2).sum(0) * (Q ** 2).sum(0) + 1e-30)


def mean_lds(scores, subsets, outputs):
    return float(np.mean(lds(np.nan_to_num(scores), subsets, outputs)))
