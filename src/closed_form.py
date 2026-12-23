"""Linear response of a trained network to oscillating weights in closed form (equation 2).

Near the solution for constant weights, the complex tone of example i in the output f(x) is

    a_i(x) = -(q d / n) grad f(x)' [s_i / eta * I + H]^(-1) g_i,    s_i = (z_i - 1)(1 - m / z_i),    z_i = exp(2 pi i c_i / T),

with the Hessian H, the gradient g_i of the loss of the example, the step size eta, the momentum m, the constant weight q and the
modulation depth d.
"""
import numpy as np

from attribution import jacobian, sigmoid


def gradient(net, th, w):
    J, f = jacobian(net, th, net.X)
    return J.T @ (w * (sigmoid(f) - net.y)) / net.n + net.weight_decay * th


def hessian(net, th, w, h=1e-4):
    p = len(th)
    H = np.zeros((p, p))
    for k in range(p):
        e = np.zeros(p)
        e[k] = h
        H[k] = (gradient(net, th + e, w) - gradient(net, th - e, w)) / (2 * h)
    return (H + H.T) / 2


def newton(net, th, w, iterations=40):
    """Newton steps with a step length that decreases the norm of the gradient."""
    g = gradient(net, th, w)
    for _ in range(iterations):
        if np.abs(g).max() < 1e-9:
            break
        ev, U = np.linalg.eigh(hessian(net, th, w))
        d, t = U @ ((U.T @ g) / np.maximum(np.abs(ev), net.weight_decay * 0.5)), 1.0
        while t > 1e-6:
            q = gradient(net, th - t * d, w)
            if np.linalg.norm(q) < np.linalg.norm(g):
                break
            t /= 2
        th, g = th - t * d, q
    return th


def minimum(net, th, w):
    """Minimum of the objective near the parameters th, with a positive definite Hessian."""
    settings = net.step_size, net.momentum
    net.step_size, net.momentum = 1.5 / net.largest_eigenvalue(th.astype(np.float32), float(w.mean())), 0.9
    for _ in range(12):
        th = net.train(w.astype(np.float32), start=th.astype(np.float32), steps=60000)
        q = newton(net, th.astype(float), w)
        if np.linalg.eigvalsh(hessian(net, q, w)).min() > 0:
            break
    net.step_size, net.momentum = settings
    return q


def predicted_tones(net, X, cycles, T, th, base=0.5, depth=1.0):
    """Complex tones (examples x outputs) for the given numbers of cycles, and the tones at zero frequency. th is a minimum."""
    ev, U = np.linalg.eigh(hessian(net, th, np.full(net.n, base)))
    J, f = jacobian(net, th, net.X)
    G = (J * (sigmoid(f) - net.y)[:, None]) @ U
    R = jacobian(net, th, X)[0] @ U
    z = np.exp(2j * np.pi * np.asarray(cycles) / T)
    s = (z - 1 - net.momentum * (1 - 1 / z)) / net.step_size
    tones = np.stack([-(G[i] / (s[i] + ev)) @ R.T for i in range(net.n)]) * base * depth / net.n
    return tones, -(G / ev) @ R.T * base * depth / net.n
