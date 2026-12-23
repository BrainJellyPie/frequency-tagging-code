"""Spectrum of the outputs for five tagged groups of examples from MagicTelescope (Figure 2(a))."""
import parallel  # noqa: F401

import os

import numpy as np

from datasets import RESULTS, SAMPLES, problem
from interactions import groups
from tagging import group_tags, spectrum

K, T, seed = 5, 40000, SAMPLES[0]
net, X, _, _ = problem(1120, seed)
rng = np.random.default_rng(seed)
g = groups(net.X, net.y, K, rng)
cycles, phases = rng.permutation(group_tags(K)), rng.uniform(0, 2 * np.pi, K)
start = net.train(0.5)
net.step_size, net.momentum = 2.0 / net.largest_eigenvalue(net.train(1.0), 1.0), 0.8
Z = net.tagged(X, cycles[g], phases[g], T, startup=T // 20, start=start)
os.makedirs(RESULTS, exist_ok=True)
np.savez_compressed(f"{RESULTS}/spectrum.npz", amplitude=np.abs(spectrum(Z))[:160].astype(np.float32), cycles=cycles)
