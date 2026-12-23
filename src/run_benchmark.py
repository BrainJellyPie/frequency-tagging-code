"""Agreement with training on subsets of the data on 20 tabular datasets (Figure 3 and Supplementary Tables 2, 6 to 8 and 10 to 12)."""
import parallel

import numpy as np

import attribution as at
from datasets import DEVELOPMENT, HELD_OUT, SAMPLES, problem, read, save
from hyperparameters import FRACTIONS, TOTAL, subsets
from package_methods import scores
from tagging import assign_tags, mean_lds, read_out, spectrum, tagged_influence

EFFORT = (7500, 15000, 30000, 60000, 120000, 240000)                                   # steps of tagged training for Figure 3(c)


def ablations(net, X, seed, step_size):
    """Read-outs without the equalizer, with consecutive numbers of cycles, with the step size of ordinary training and with a small depth."""
    out, settings = {}, (net.step_size, net.momentum)
    net.step_size, net.momentum = step_size, 0.8
    startup = TOTAL // 21
    start = lambda order: net.train(0.5, order_seed=order)
    r = np.random.default_rng(seed + 5)
    cycles, phases = r.permutation(net.n) + 5, r.uniform(0, 2 * np.pi, net.n)
    Z = net.tagged(X, cycles, phases, TOTAL - startup, startup=startup, start=start(1001))
    out["Ablation, consecutive numbers of cycles"] = read_out(Z, cycles, phases)[0]
    cycles, phases, _ = assign_tags(net.n, np.random.default_rng(seed))
    Z = net.tagged(X, cycles, phases, (TOTAL - startup) // 10 * 10, startup=startup, start=start(1001))
    out["Ablation, no equalizer"] = (spectrum(Z)[cycles] * np.exp(-1j * phases)[:, None]).real
    net.step_size, net.momentum = settings
    out["Ablation, step size of ordinary training"] = tagged_influence(net, X, TOTAL, seed, own_step=True)[0]
    out["Ablation, modulation depth of 0.1"] = tagged_influence(net, X, TOTAL, seed, depth=0.1)[0]
    return out


def sampling(net, X, seed, h):
    networks = round((TOTAL + net.steps) / net.steps)
    M, Y = at.train_subsets(net, X, networks, np.random.default_rng(seed + 11))
    return {"Data Banzhaf": at.banzhaf(M, Y), "Datamodels, ridge": at.datamodel_ridge(M, Y, float(h["Datamodels, ridge"])),
            "Datamodels, lasso": at.datamodel_lasso(M, Y, float(h["Datamodels, lasso"])), "Data Shapley": at.data_shapley(net, X, networks, np.random.default_rng(seed + 12)),
            "Complementary pairs": at.complementary_pairs(net, X, networks, np.random.default_rng(seed + 13))}


def job(task):
    openml_id, seed, chosen = task
    net, X, y, name = problem(openml_id, seed)
    tagging, record = tagged_influence(net, X, TOTAL, seed)
    common = {"Frequency tagging": tagging, **ablations(net, X, seed, record["step_size"]), **sampling(net, X, seed, chosen["0.5"]), "SOURCE": at.source(net, X)}
    if seed == SAMPLES[0]:
        common.update({"Final-output derivative": at.final_output_derivative(net, X), "Leave-one-out": at.leave_one_out(net, X)})
    fixed = ["TracIn", "Gradient cosine", "Gradient dot product", "Representer points"]
    tuned = {f: {m: f"{m}|{v}" for m, v in chosen[f].items() if not m.startswith(("Datamodels", "Averaged", "Combined", "Influence, Gauss", "Influence, matched"))} for f in FRACTIONS}
    P = scores(net, X, y, {*fixed, *(r for f in FRACTIONS for r in tuned[f].values())})
    common.update({m: P[m] for m in fixed})
    row = dict(data=name, openml_id=openml_id, seed=seed, held_out=openml_id in HELD_OUT, parameters=net.p, lds={}, even_share=float(record["even_share"].mean()),
               noise_share=record["noise_share"], step_size=record["step_size"], halved=record["halved"])
    for f in FRACTIONS:
        q, M_Y = float(f), subsets(net, X, f, seed)
        A = {**common, **{m: P[r] for m, r in tuned[f].items()}}
        for m, w in (("Influence, Gauss-Newton", 1.0), ("Influence, matched weight", q)):
            d = float(chosen[f][m])
            A[m] = at.influence(net, X, w)[d]
        if f != "0.5":
            A["Frequency tagging"] = tagged_influence(net, X, TOTAL, seed, base=q, depth=1.0)[0]
        row["lds"][f] = {m: mean_lds(v, *M_Y) for m, v in A.items()}
        if f == "0.5" and seed == SAMPLES[0]:
            M, Y = at.train_subsets(net, X, 2000, np.random.default_rng(seed + 21))
            row["additive_model"] = mean_lds(at.datamodel_ridge(M, Y, 0.3), *M_Y)
            effect = at.banzhaf(M, Y).ravel()                                          # difference between the mean outputs with and without an example
            row["reference_correlation"] = {m: float(np.corrcoef(v.ravel(), effect)[0, 1]) for m, v in A.items() if m not in ("TRAK", "KNN-Shapley")}
            row["effort"] = {}
            for total in EFFORT:
                b = round((total + net.steps) / net.steps)
                row["effort"][str(b)] = {"Frequency tagging": mean_lds(tagged_influence(net, X, total, seed + 1)[0], *M_Y),
                                         "Data Banzhaf": mean_lds(at.banzhaf(M[:b], Y[:b]), *M_Y),
                                         "Datamodels, ridge": mean_lds(at.datamodel_ridge(M[:b], Y[:b], float(chosen[f]["Datamodels, ridge"])), *M_Y),
                                         "Datamodels, lasso": mean_lds(at.datamodel_lasso(M[:b], Y[:b], float(chosen[f]["Datamodels, lasso"])), *M_Y)}
    return row


if __name__ == "__main__":
    chosen = read("hyperparameters")
    save("benchmark", parallel.run(job, [(d, s, chosen) for s in SAMPLES for d in DEVELOPMENT + HELD_OUT]))
