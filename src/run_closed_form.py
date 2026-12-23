"""Closed form of the linear response compared with tagged training on six tabular datasets (Figure 2(b) to (d) and Supplementary Table 3)."""
import parallel

import numpy as np

from closed_form import minimum, predicted_tones
from datasets import SAMPLES, problem, save
from tagging import assign_tags, spectrum

DATASETS = [1120, 151, 37, 1590, 44, 45026]
T = 40000


def job(openml_id, seed=SAMPLES[0]):
    net, X, _, name = problem(openml_id, seed)
    th = minimum(net, net.train(0.5), np.full(net.n, 0.5))
    net.step_size, net.momentum = 2.0 / net.largest_eigenvalue(th.astype(np.float32)), 0.8
    out, r = dict(data=name, openml_id=openml_id, seed=seed, T=T), np.random.default_rng(seed)
    for depth in (0.02, 1.0):
        parts = []
        for repetition, factor in enumerate((1, 3)):                                   # numbers of cycles up to 799 and three times these numbers
            cycles, phases, _ = assign_tags(net.n, np.random.default_rng(seed + repetition), 0.0)
            cycles = cycles * factor
            predicted, slow = predicted_tones(net, X, cycles, T, th, depth=depth)
            Z = net.tagged(X, cycles, phases, T, depth=depth, stride=4, startup=4000, start=th.astype(np.float32))
            measured = spectrum(Z)[cycles] * np.exp(-1j * phases)[:, None]
            power = (slow ** 2).sum(1)                                                 # regression on the tones at zero frequency
            parts.append((cycles, (measured * slow).sum(1) / power, (predicted * slow).sum(1) / power, power, measured, predicted))
        cycles, b, b_predicted, power, m, p = [np.concatenate(v) for v in zip(*parts)]
        x, y = np.r_[p.real.ravel(), p.imag.ravel()], np.r_[m.real.ravel(), m.imag.ravel()]
        k = r.choice(m.size, 1500, replace=False)
        out[f"depth_{depth:g}"] = dict(cycles=cycles.tolist(), measured=[b.real.tolist(), b.imag.tolist()], predicted=[b_predicted.real.tolist(), b_predicted.imag.tolist()], power=power.tolist(),
                                       correlation=float(np.corrcoef(x, y)[0, 1]), slope=float(x @ y / (x @ x)), points=np.c_[m.real.ravel()[k], p.real.ravel()[k]].tolist())
    return out


if __name__ == "__main__":
    save("closed_form", parallel.run(job, DATASETS))
