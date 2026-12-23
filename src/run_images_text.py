"""Agreement with training on subsets for images and text (Figure 4(a) and (b) and Supplementary Table 13). Runs in the environment of
requirements_packages.txt."""
import parallel

import numpy as np
import torch

import image_text as it
from attribution import banzhaf, datamodel_ridge
from datasets import RESULTS, SAMPLES, read, save
from package_methods import compute, influence_gauss_newton
from tagging import assign_tags, even_share, mean_lds, read_out, stable_training


def train_subsets(net, X, y, m, rng):
    M = np.stack([rng.permutation(net.n) < net.n // 2 for _ in range(m)])
    return M, np.stack([it.margin(net.out(net.train(k.astype(np.float32)), X), y, net.classes) for k in M])


def tagging(net, X, y, total, seed):
    """Tagged training and the read-outs, with the slow drift of the outputs fitted together with the tones."""
    start = net.train(np.full(net.n, 0.5, np.float32))
    settings = net.step_size, net.momentum
    net.step_size, net.momentum = 2.0 / net.largest_eigenvalue(start), 0.8
    cycles, phases, blanks = assign_tags(net.n, np.random.default_rng(seed))
    T = int(total / 1.05)
    stride = max(1, T // (4 * cycles.max()))
    T -= T % stride
    Z, halved = stable_training(net, lambda: net.tagged(X, cycles, phases, T, stride, int(0.05 * T), start), net.out(start, X))
    net.step_size, net.momentum = settings
    Z = it.margin(Z, y, net.classes).astype(float)
    return read_out(Z, cycles, phases, blanks, it.DRIFT)[0], float(even_share(Z, cycles).mean()), halved


def job(task):
    name, seed, chosen = task
    net, X, y = it.problem(name, seed)
    h, total = chosen[it.KIND[name]], it.STEPS[it.KIND[name]]
    M_Y = train_subsets(net, X, y, 100, np.random.default_rng(seed + 77))
    state = net.train()
    outputs = net.out(state, X)
    a, share, halved = tagging(net, X, y, total, seed)
    A = {"Frequency tagging": a}
    M, Y = train_subsets(net, X, y, round((total + net.steps) / net.steps), np.random.default_rng(seed + 11))
    A["Data Banzhaf"], A["Datamodels, ridge"] = banzhaf(M, Y), datamodel_ridge(M, Y, float(h["Datamodels, ridge"]))
    X_, y_ = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=net.y.dtype)
    d = float(h["Influence, Gauss-Newton"])
    A["Influence, Gauss-Newton"] = influence_gauss_newton(net.model(state), net.X, net.y, X_, y_, net.classes, net.weight_decay, (d,))[d]
    d = 2 * float(h["Influence, matched weight"])                                       # half the loss equals twice the weight decay and the damping
    half = net.train(np.full(net.n, 0.5, np.float32))
    A["Influence, matched weight"] = influence_gauss_newton(net.model(half), net.X, net.y, X_, y_, net.classes, 2 * net.weight_decay, (d,))[d]
    checkpoints, th = [], {k: v.clone() for k, v in net.start.items()}
    for _ in range(8):
        th = net.train(start=th, steps=net.steps // 8)
        checkpoints.append(th)
    requests = {"TracIn", "Gradient cosine", "Gradient dot product", *(f"{m}|{v}" for m, v in h.items() if m not in ("Influence, Gauss-Newton", "Influence, matched weight", "Datamodels, ridge"))}
    P = compute(net.make, state, checkpoints, [net.train(seed=9000 + i) for i in range(3)], net.X.numpy(), net.y.numpy(), X, y, net.classes, net.step_size, net.weight_decay, requests)
    A.update({r.partition("|")[0]: v for r, v in P.items()})
    correct = (outputs.argmax(1) if net.classes > 1 else outputs[:, 0] > 0) == y
    row = dict(data=name, seed=seed, parameters=sum(v.numel() for v in state.values()), accuracy=float(correct.mean()), even_share=share, halved=halved, lds={m: mean_lds(v, *M_Y) for m, v in A.items()})
    return row, (a, correct, y, X, net.X.numpy())


def examples(values, number=5):
    """Training images with the largest influence for two images of digits and three images of clothes. The test images have the read-outs with
    the largest standard deviation among the correctly classified images, with at most one image from each class."""
    test, raise_, lower = [], [], []
    for name, k in (("mnist", 2), ("fashion", 3)):
        a, correct, y, X, X_train = values[name]
        used = []
        for e in np.argsort(-a.std(0) * correct):
            if len(used) < k and correct[e] and y[e] not in used:
                used.append(y[e])
                order = np.argsort(-a[:, e])
                test.append(X[e, 0])
                raise_.append(X_train[order[:number], 0])
                lower.append(X_train[order[::-1][:number], 0])
    np.savez_compressed(f"{RESULTS}/image_examples.npz", test=np.array(test), raise_margin=np.array(raise_), lower_margin=np.array(lower))


if __name__ == "__main__":
    chosen = read("hyperparameters")
    tasks = [(d, s, chosen) for s in SAMPLES[:2] for d in it.NAMES]
    rows, values = zip(*parallel.run(job, tasks))
    save("images_text", list(rows))
    examples({t[0]: v for t, v in zip(tasks, values) if t[1] == SAMPLES[0]})
