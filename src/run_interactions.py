"""Interactions between ten groups of training examples on 20 tabular datasets (Figure 5 and Supplementary Tables 15 and 16)."""
import parallel

import numpy as np

import interactions as ia
from datasets import DEVELOPMENT, HELD_OUT, RESULTS, SAMPLES, problem, read, save
from hyperparameters import TOTAL

K = 10
EFFORT = (7500, 15000, 30000, 60000, 120000)
EXAMPLE = (1120, SAMPLES[0])                                                           # MagicTelescope, shown in Figure 5(a) and (b)


def job(task):
    openml_id, seed, chosen = task
    repetitions, (ridge, scale) = int(chosen["Repetitions"]), map(float, chosen["Quadratic datamodel"].split(","))
    net, X, _, name = problem(openml_id, seed)
    g = ia.groups(net.X, net.y, K, np.random.default_rng(seed * 7919 + openml_id))
    M, Y = ia.train_all_subsets(net, X, g, K)
    single, double, joint_fraction = ia.reference(M, Y)
    individual, joint, share = ia.tagged_interactions(net, X, g, K, TOTAL, repetitions, np.random.default_rng(seed))
    networks = round((TOTAL + net.steps) / net.steps)
    A = {"Frequency tagging": joint, "Uniform sampling": ia.uniform_sampling(M, Y, networks, np.random.default_rng(seed)),
         "Quadratic datamodel": ia.quadratic_datamodel(M, Y, networks, np.random.default_rng(seed), ridge, scale), "Mixed difference": ia.mixed_difference(M, Y),
         "Second derivative": ia.second_derivative(net, X, g, K), **ia.package_estimators(Y, K, networks, seed)}
    effort = {}
    for total in EFFORT:
        b, r = round((total + net.steps) / net.steps), max(1, round(repetitions * total / TOTAL))
        E = {"Frequency tagging": ia.tagged_interactions(net, X, g, K, total, r, np.random.default_rng(seed + 1))[1],
             "Quadratic datamodel": ia.quadratic_datamodel(M, Y, b, np.random.default_rng(seed + 1), ridge, scale), **ia.package_estimators(Y, K, b, seed + 1, ("ProxySPEX", "ProxySHAP"))}
        effort[str(b)] = {m: ia.correlation(v, double) for m, v in E.items()}
    row = dict(data=name, openml_id=openml_id, seed=seed, correlation={m: ia.correlation(v, double) for m, v in A.items()}, top_five={m: ia.overlap(v, double) for m, v in A.items()},
               individual=ia.correlation(individual, single), joint_fraction=joint_fraction.tolist(), even_share=share.tolist(), effort=effort)
    return row, dict(reference=double, read_out=joint, groups=g)


if __name__ == "__main__":
    chosen = read("hyperparameters")["interactions"]
    tasks = [(d, s, chosen) for s in SAMPLES[:2] for d in DEVELOPMENT + HELD_OUT]
    rows, values = zip(*parallel.run(job, tasks))
    save("interactions", list(rows))
    x = values[[t[:2] for t in tasks].index(EXAMPLE)]
    scaled = lambda k: np.concatenate([(v[k] / v[k].std(0)).ravel() for v in values]).astype(np.float32)
    np.savez_compressed(f"{RESULTS}/interaction_examples.npz", reference=x["reference"], read_out=x["read_out"], groups=x["groups"], pairs=np.array(ia.pairs(K)),
                        output=int(np.argmax(x["reference"].std(0))), all_reference=scaled("reference"), all_read_out=scaled("read_out"))
