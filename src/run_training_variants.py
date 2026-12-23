"""Agreement with training on subsets for eight variants of the network and its training on six tabular datasets (Figure 4(c) and Supplementary Table 14)."""
import parallel

import numpy as np

import attribution as at
from datasets import SAMPLES, problem, read, save
from hyperparameters import TOTAL
from networks import Network
from package_methods import scores
from tagging import mean_lds, tagged_influence

DATASETS = [1120, 151, 37, 1590, 44, 45026]
VARIANTS = {"2 internal layers": dict(hidden=(16, 16), step_size=0.3), "3 internal layers": dict(hidden=(16, 16, 16), step_size=0.3),
            "ReLU": dict(hidden=(16, 16), activation="relu", step_size=0.1), "64 units": dict(hidden=(64,)), "Adam": dict(optimizer="adam", step_size=0.005),
            "Batches of 50": dict(batch=50, step_size=0.1, steps=3000), "Weight decay 0.0005": dict(weight_decay=5e-4, steps=3000), "Weight decay 0.01": dict(weight_decay=1e-2)}
PACKAGES = ("Influence, full Hessian", "Influence, conjugate gradient", "Arnoldi influence", "DataInf", "EK-FAC", "TRAK")


def job(task):
    variant, openml_id, seed, h = task
    base, X, y, name = problem(openml_id, seed)
    net = Network(base.X, base.y, seed=seed, **VARIANTS[variant])
    r = np.random.default_rng(seed + 77)

    def train_subsets(m, first):
        M = np.stack([r.permutation(net.n) < net.n // 2 for _ in range(m)])
        return M, np.stack([net.out(net.train(k.astype(np.float32), order_seed=first + i), X).ravel() for i, k in enumerate(M)])
    M_Y = train_subsets(200, 0)
    total = TOTAL * net.steps // 1500
    A = {"Frequency tagging": tagged_influence(net, X, total, seed, own_step=net.batch > 0)[0], "Influence, Gauss-Newton": at.influence(net, X)[float(h["Influence, Gauss-Newton"])]}
    d = float(h["Influence, matched weight"])
    A["Influence, matched weight"] = at.influence(net, X, 0.5, (d,))[d]
    d = float(h["Averaged influence"])
    A["Averaged influence"] = at.averaged_influence(net, X, 0.5, 0, (d,))[40][d]
    M, Y = train_subsets(round((total + net.steps) / net.steps), 1000)
    A["Data Banzhaf"], A["Datamodels, ridge"] = at.banzhaf(M, Y), at.datamodel_ridge(M, Y, 0.3)
    A.update({q.partition("|")[0]: v for q, v in scores(net, X, y, {"TracIn", *(f"{m}|{h[m]}" for m in PACKAGES)}).items()})
    return dict(variant=variant, data=name, openml_id=openml_id, seed=seed, lds={m: mean_lds(v, *M_Y) for m, v in A.items()})


if __name__ == "__main__":
    h = read("hyperparameters")["0.5"]
    save("training_variants", parallel.run(job, [(s, d, SAMPLES[0], h) for s in VARIANTS for d in DATASETS]))
