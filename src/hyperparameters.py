"""Hyperparameters of the competing methods and of the read-outs of interactions from a grid search on the development data.

    python hyperparameters.py tabular         gradient methods, TRAK and KNN-Shapley, for each fraction of data retained
    python hyperparameters.py sampling        ridge and lasso datamodels, quadratic datamodel
    python hyperparameters.py averaged        averaged influence functions and their combination with frequency tagging
    python hyperparameters.py interactions    number of repetitions of tagged training for the interactions of groups
    python hyperparameters.py images_text     all methods for images and text (in the environment of requirements_packages.txt)

The best values are stored in results/hyperparameters.json and the scores on the development data in results/development_scores.json.
"""
import parallel

import json
import os
import sys

import numpy as np

import attribution as at
from datasets import DEVELOPMENT, RESULTS, SAMPLES_DEVELOPMENT, problem, read, save
from tagging import mean_lds, tagged_influence

TOTAL = 60000                                                                          # steps of tagged training
FRACTIONS = {"0.5": (200, 77), "0.75": (100, 78), "0.9": (100, 79)}                    # number of subsets and offset of the random seed
DAMPED = ("Influence, full Hessian", "Influence, conjugate gradient", "Arnoldi influence", "DataInf", "LiSSA", "EK-FAC", "K-FAC")
RELATIVE = ("LoGra", "FactGraSS")
STEPS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
TABULAR = [f"{m}|{d:g}" for m in DAMPED for d in STEPS] + [f"{m}|{d:g}" for m in RELATIVE for d in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)] + \
          [f"TRAK|{k},{r:g}" for k in (32, 64, 128) for r in (0, 0.1, 1, 10, 100, 1000, 10000)] + [f"KNN-Shapley|{k}" for k in (3, 5, 10, 20, 50, 100)]
RIDGE, LASSO = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
PAIR_RIDGE, PAIR_SCALE = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.05, 0.1, 0.3, 1.0, 3.0), (0.15, 0.25, 0.35, 0.5, 0.7, 1.0)
AVERAGED = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
COMBINED = (0.5, 1.0, 2.0)                                                             # weight of the averaged influence in the combined score
IMAGES_TEXT = (1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)


def subsets(net, X, fraction, seed):
    """Random subsets of the examples and the outputs of the networks trained on the subsets."""
    m, offset = FRACTIONS[fraction]
    return at.train_subsets(net, X, m, np.random.default_rng(seed + offset), float(fraction))


def unit(a):
    return a / np.sqrt((a ** 2).mean(0, keepdims=True) + 1e-30)


def gauss_newton(net, X, fraction):
    out = {f"Influence, Gauss-Newton|{d:g}": v for d, v in at.influence(net, X, 1.0).items()}
    out.update({f"Influence, matched weight|{d:g}": v for d, v in at.influence(net, X, fraction).items()})
    return out


def tabular(task):
    from package_methods import scores
    net, X, y, _ = problem(*task)
    packages = scores(net, X, y, TABULAR)
    out = {}
    for f in FRACTIONS:
        M, Y = subsets(net, X, f, task[1])
        out[f] = {k: mean_lds(v, M, Y) for k, v in {**packages, **gauss_newton(net, X, float(f))}.items()}
    return out


def sampling(task):
    net, X, _, _ = problem(*task)
    M, Y = subsets(net, X, "0.5", task[1])
    S, O = at.train_subsets(net, X, 41, np.random.default_rng(task[1] + 11))
    return {**{f"Datamodels, ridge|{r:g}": mean_lds(at.datamodel_ridge(S, O, r), M, Y) for r in RIDGE},
            **{f"Datamodels, lasso|{l:g}": mean_lds(at.datamodel_lasso(S, O, l), M, Y) for l in LASSO}}


def group_problem(task, K=10):
    from interactions import groups, reference, train_all_subsets
    net, X, _, _ = problem(*task)
    g = groups(net.X, net.y, K, np.random.default_rng(task[1] * 7919 + task[0]))
    M, Y = train_all_subsets(net, X, g, K)
    return net, X, g, M, Y, reference(M, Y)


def quadratic(task):
    from interactions import correlation, quadratic_datamodel
    _, _, _, M, Y, (_, double, _) = group_problem(task)
    return {f"Quadratic datamodel|{r:g},{s:g}": correlation(quadratic_datamodel(M, Y, 41, np.random.default_rng(task[1]), r, s), double) for r in PAIR_RIDGE for s in PAIR_SCALE}


def repetitions(task):
    from interactions import correlation, tagged_interactions
    net, X, g, M, Y, (_, double, _) = group_problem(task)
    return {f"Repetitions|{r}": correlation(tagged_interactions(net, X, g, 10, TOTAL, r, np.random.default_rng(task[1]))[1], double) for r in (1, 2, 4, 8, 16)}


def averaged(task):
    net, X, _, _ = problem(*task)
    out = {}
    for f in FRACTIONS:
        M, Y = subsets(net, X, f, task[1])
        A = at.averaged_influence(net, X, float(f), task[1], AVERAGED)[40]
        out[f] = {f"Averaged influence|{d:g}": mean_lds(v, M, Y) for d, v in A.items()}
        if f == "0.5":
            t = unit(tagged_influence(net, X, TOTAL, task[1])[0])
            out[f].update({f"Combined|{d:g},{w:g}": mean_lds(t + w * unit(v), M, Y) for d, v in A.items() for w in COMBINED})
    return out


def images_text(name):
    import torch
    import image_text as it
    from package_methods import DAMPED, FACTORED, compute, influence_gauss_newton
    net, X, y = it.problem(name, 50)
    r = np.random.default_rng(50 + 77)
    M = np.stack([r.permutation(net.n) < net.n // 2 for _ in range(60)])
    Y = np.stack([it.margin(net.out(net.train(m.astype(np.float32)), X), y, net.classes) for m in M])
    requests = [f"{m}|{d:g}" for m in (*DAMPED[1:], *FACTORED) for d in IMAGES_TEXT]
    requests += [f"TRAK|{k},{g:g}" for k in (64, 128, 256) for g in (0, 1, 100, 10000)] + [f"KNN-Shapley|{k}" for k in (3, 10, 20, 50)]
    state = net.train()
    ensemble = [net.train(seed=9000 + i) for i in range(3)]
    out = compute(net.make, state, [state], ensemble, net.X.numpy(), net.y.numpy(), X, y, net.classes, net.step_size, net.weight_decay, requests)
    A, B = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=net.y.dtype)
    out.update({f"Influence, Gauss-Newton|{d:g}": v for d, v in influence_gauss_newton(net.model(state), net.X, net.y, A, B, net.classes, net.weight_decay, STEPS).items()})
    half = net.train(np.full(net.n, 0.5, np.float32))                                  # half the loss equals twice the weight decay and the damping
    v = influence_gauss_newton(net.model(half), net.X, net.y, A, B, net.classes, 2 * net.weight_decay, [2 * d for d in STEPS])
    out.update({f"Influence, matched weight|{d:g}": v[2 * d] for d in STEPS})
    return {k: mean_lds(v, M, Y) for k, v in out.items()}


def mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def best(score):
    """Hyperparameter with the highest score for every method."""
    out = {}
    for k, v in score.items():
        method, _, value = k.partition("|")
        if method not in out or v > score[f"{method}|{out[method]}"]:
            out[method] = value
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    chosen, grid = [read(f) if os.path.exists(f"{RESULTS}/{f}.json") else {} for f in ("hyperparameters", "development_scores")]
    tasks = [(d, s) for d in DEVELOPMENT for s in SAMPLES_DEVELOPMENT]
    one = [(d, SAMPLES_DEVELOPMENT[0]) for d in DEVELOPMENT]
    if what in ("tabular", "averaged"):
        rows = parallel.run(tabular if what == "tabular" else averaged, tasks)
        for f in FRACTIONS:
            m = mean([r[f] for r in rows])
            grid.setdefault(f, {}).update(m)
            b = best(m)
            if "Combined" in b:                                                        # weight for the damping of the averaged influence
                d = b["Averaged influence"]
                b["Combined"] = max((f"{w:g}" for w in COMBINED), key=lambda w: m[f"Combined|{d},{w}"])
            chosen.setdefault(f, {}).update(b)
    elif what == "sampling":
        m, q = mean(parallel.run(sampling, tasks)), mean(parallel.run(quadratic, one))
        grid["0.5"], grid["interactions"] = {**grid.get("0.5", {}), **m}, {**grid.get("interactions", {}), **q}
        for f in FRACTIONS:
            chosen.setdefault(f, {}).update(best(m))
        chosen.setdefault("interactions", {}).update(best(q))
    elif what == "interactions":
        m = mean(parallel.run(repetitions, one))
        grid.setdefault("interactions", {}).update(m)
        close = [int(k.split("|")[1]) for k, v in m.items() if v > max(m.values()) - 0.001]
        chosen.setdefault("interactions", {})["Repetitions"] = str(min(close))             # smallest number among equally accurate numbers
    else:
        for kind, r in zip(("images", "text"), parallel.run(images_text, ("mnist", "sms"))):
            grid[kind], chosen[kind] = r, {**best(r), "Datamodels, ridge": "0.3"}
    save("hyperparameters", chosen)
    save("development_scores", grid)
    print(json.dumps(chosen, indent=1))
