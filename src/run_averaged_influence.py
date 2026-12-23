"""Influence functions averaged over networks trained on random subsets, combined scores, and the length of the start-up period (Table 1,
Supplementary Table 9 and Supplementary Note 3)."""
import parallel

import numpy as np

import attribution as at
from datasets import DEVELOPMENT, HELD_OUT, SAMPLES, problem, read, save
from hyperparameters import FRACTIONS, TOTAL, subsets, unit
from tagging import mean_lds, tagged_influence


def job(task):
    openml_id, seed, chosen = task
    net, X, _, name = problem(openml_id, seed)
    row = dict(data=name, openml_id=openml_id, seed=seed, averaged={})
    for f in FRACTIONS:
        M_Y = subsets(net, X, f, seed)
        d = float(chosen[f]["Averaged influence"])
        A = {b: v[d] for b, v in at.averaged_influence(net, X, float(f), seed, (d,), (20, 40, 80) if f == "0.5" else (40,)).items()}
        row["averaged"][f] = {str(b): mean_lds(v, *M_Y) for b, v in A.items()}
        if f == "0.5":
            w = float(chosen[f]["Combined"])
            complete, half = tagged_influence(net, X, TOTAL, seed)[0], tagged_influence(net, X, TOTAL // 2, seed)[0]
            row["tagging"] = {"21": mean_lds(half, *M_Y), "41": mean_lds(complete, *M_Y)}
            row["combined"] = {"41": mean_lds(unit(half) + w * unit(A[20]), *M_Y), "81": mean_lds(unit(complete) + w * unit(A[40]), *M_Y)}
            long = tagged_influence(net, X, 2 * TOTAL / 1.05, seed, startup=1.0)[0]
            row["startup"] = {"0.05": mean_lds(complete, *M_Y), "1": mean_lds(long, *M_Y)}
    return row


if __name__ == "__main__":
    chosen = read("hyperparameters")
    rows = parallel.run(job, [(d, s, chosen) for s in SAMPLES for d in DEVELOPMENT + HELD_OUT])
    save("averaged_influence", rows)
    print("start-up period:", {k: round(float(np.mean([r["startup"][k] for r in rows])), 3) for k in rows[0]["startup"]})
