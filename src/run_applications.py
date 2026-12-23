"""Error rates and agreement of the sign, removal of supporting examples, and detection of label errors on 20 tabular datasets (Figures 2 and 6
and Supplementary Tables 4 and 17 to 20).

    python run_applications.py error_rates | removal | label_errors
"""
import parallel

import sys

import numpy as np
from scipy.stats import norm, rankdata

import attribution as at
from datasets import DEVELOPMENT, HELD_OUT, SAMPLES, problem, read, save
from hyperparameters import TOTAL
from networks import Network
from package_methods import scores
from tagging import response, spectrum, tagged_influence

REMOVED = (4, 8, 16, 32, 64)
PACKAGES = ("Influence, full Hessian", "Influence, conjugate gradient", "Arnoldi influence", "DataInf", "LiSSA", "EK-FAC", "TRAK", "KNN-Shapley")


# ------------------------------------------------------------------ comparison with the blank tags
def error_rates(task):
    openml_id, seed, _ = task
    net, X, _, name = problem(openml_id, seed)
    nominal = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    normal, empirical, ratios, P = [], [], [], []
    for repetition in range(2):
        q = tagged_influence(net, X, TOTAL, seed * 10 + repetition, blank=0.2)[1]
        F, c = spectrum(q["Z"]), q["cycles"]
        reference, tested = q["blanks"][::2], q["blanks"][1::2]
        A = F[c] * np.exp(-1j * q["phases"])[:, None]
        r = response(A, c, reference, F)
        level = lambda z: np.sqrt(r["noise_at"](z))[:, None]
        output = np.sqrt((np.abs(F[reference]) ** 2 / level(reference) ** 2).mean(0) / 2)
        rng = np.random.default_rng(seed + repetition)
        rotated = lambda z: F[z] * np.exp(1j * rng.uniform(0, 2 * np.pi, F[z].shape)) / level(z) / output
        blank = rotated(tested).real.ravel()
        noise = rotated(reference)
        noise = np.sort(np.abs(np.r_[noise.real.ravel(), noise.imag.ravel()]))
        p_value = lambda v: (1 + len(noise) - np.searchsorted(noise, np.abs(v))) / (1 + len(noise))
        normal.append(2 * norm.sf(np.abs(blank)))
        empirical.append(p_value(blank))
        ratios.append(((A * np.exp(-1j * r["phase"])[:, None]).real / level(c) / output).ravel())
        P.append(p_value(ratios[-1]))
    normal, empirical = np.concatenate(normal), np.concatenate(empirical)
    a, b = ratios
    edges = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 50])
    k = np.digitize(np.abs(a), edges) - 1
    bins = range(len(edges) - 1)
    o = np.sort(P[0])
    below = np.flatnonzero(o <= 0.05 * np.arange(1, len(o) + 1) / len(o))                 # procedure of Benjamini and Hochberg
    histogram = lambda v: np.histogram(v, bins=np.linspace(-8, 8, 81))[0].tolist()
    return dict(data=name, openml_id=openml_id, seed=seed, nominal=nominal.tolist(), observed=[float((empirical <= l).mean()) for l in nominal], observed_normal=[float((normal < l).mean()) for l in nominal],
                edges=edges.tolist(), same_sign=[float((np.sign(a[k == j]) == np.sign(b[k == j])).mean()) if (k == j).sum() > 20 else np.nan for j in bins], count=[int((k == j).sum()) for j in bins],
                significant=float((below[-1] + 1) / len(o)) if len(below) else 0.0, correlation=float(np.corrcoef(a, b)[0, 1]),
                histogram_blank=histogram(np.sign(norm.rvs(size=len(normal), random_state=0)) * norm.isf(normal / 2)), histogram_examples=histogram(a))


# ------------------------------------------------------------------ removal of supporting examples
def removal(task):
    openml_id, seed, chosen = task
    net, X, y, name = problem(openml_id, seed, n_test=30)
    original = net.out(net.train(), X)[:, 0]
    sign, h, q = np.sign(original), chosen["0.5"], chosen["0.9"]
    A = {"Frequency tagging": tagged_influence(net, X, TOTAL, seed)[0], "Influence, Gauss-Newton": at.influence(net, X)[float(h["Influence, Gauss-Newton"])]}
    d = float(q["Influence, matched weight"])
    A["Influence, matched weight"] = at.influence(net, X, 0.9, (d,))[d]
    d = float(q["Averaged influence"])
    A["Averaged influence"] = at.averaged_influence(net, X, 0.9, 0, (d,))[40][d]
    M, Y = at.train_subsets(net, X, round((TOTAL + net.steps) / net.steps), np.random.default_rng(seed + 11))
    A["Data Banzhaf"], A["Datamodels, ridge"] = at.banzhaf(M, Y), at.datamodel_ridge(M, Y, 0.3)
    A.update({r.partition("|")[0]: v for r, v in scores(net, X, y, {"TracIn", *(f"{m}|{h[m]}" for m in PACKAGES)}).items()})
    A["Random removal"] = np.random.default_rng(seed).normal(size=(net.n, len(X)))
    methods = {}
    for m, v in A.items():
        order = np.argsort(-v * sign[None], 0)
        D = np.zeros((len(REMOVED), len(X)))
        for i, k in enumerate(REMOVED):
            for e in range(len(X)):
                w = np.ones(net.n, np.float32)
                w[order[:k, e]] = 0
                D[i, e] = net.out(net.train(w), X[e:e + 1])[0, 0]
        methods[m] = dict(decrease=((original[None] - D) * sign[None]).mean(1).tolist(), reversed=((D * sign[None]) < 0).mean(1).tolist())
    return dict(data=name, openml_id=openml_id, seed=seed, removed=list(REMOVED), scale=float(np.abs(original).mean()), methods=methods)


# ------------------------------------------------------------------ label errors
def auc(score, positive):
    r, p = rankdata(score), positive.sum()
    return float((r[positive].sum() - p * (p + 1) / 2) / (p * (len(positive) - p)))


def label_errors(task):
    from sklearn.ensemble import RandomForestClassifier
    openml_id, seed, chosen = task
    clean, X_test, y_test, name = problem(openml_id, seed)
    rng, n = np.random.default_rng(seed + 31), clean.n
    wrong = np.zeros(n, bool)
    wrong[rng.permutation(n)[: n // 10]] = True
    y = np.where(wrong, 1 - clean.y, clean.y)
    s = 2 * y - 1
    net = Network(clean.X, y, seed=seed)
    X = net.X
    a, record = tagged_influence(net, X, TOTAL, seed)
    mean, own = record["Z"].mean(0), np.diag(a)
    S = {"Frequency tagging": -s * (mean - own), "Influence on itself alone": s * own, "Mean output alone": -s * mean, "Training loss": -s * net.out(net.train(), X)[:, 0],
         "Self-influence, Gauss-Newton": s * np.diag(at.influence(net, X)[float(chosen["0.5"]["Influence, Gauss-Newton"])])}
    th, tracin, margin = net.start.copy(), 0, 0
    for _ in range(30):
        th = net.train(start=th, steps=net.steps // 30)
        J, f = at.jacobian(net, th, X)
        margin = margin + s * f
        tracin = tracin + (J ** 2).sum(1) * (y - at.sigmoid(f)) ** 2
    S["Area under the margin"], S["TracIn self-influence"] = -margin, tracin
    S["KNN-Shapley"] = -(at.knn_shapley(net, X_test) * (2 * y_test - 1)[None]).sum(1)
    rng.permutation(n)
    repetitions, out = round(TOTAL / net.steps / 5), np.zeros(n)
    for r in range(repetitions):
        for fold in np.array_split(rng.permutation(n), 5):
            w = np.ones(n, np.float32)
            w[fold] = 0
            out[fold] += net.out(net.train(w), X[fold])[:, 0]
        if r == 0:
            S["Confident learning, once"] = -s * out
    S["Confident learning, repeated"] = -s * out
    forest = RandomForestClassifier(500, oob_score=True, random_state=seed, n_jobs=1).fit(X, y)
    S["Data-OOB"] = -forest.oob_decision_function_[np.arange(n), y.astype(int)]
    return dict(data=name, openml_id=openml_id, seed=seed, auc={m: auc(np.nan_to_num(v), wrong) for m, v in S.items()})


if __name__ == "__main__":
    what, chosen = sys.argv[1], read("hyperparameters")
    samples = SAMPLES[:1] if what == "removal" else SAMPLES[:2]
    save(what, parallel.run(dict(error_rates=error_rates, removal=removal, label_errors=label_errors)[what], [(d, s, chosen) for s in samples for d in DEVELOPMENT + HELD_OUT]))
