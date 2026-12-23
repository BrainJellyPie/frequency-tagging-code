"""Competing methods for individual effects from public packages, applied to the same trained networks.

    dattri       influence functions (full Hessian, conjugate gradients, LiSSA, Arnoldi), DataInf, TracIn, gradient similarity,
                 representer points, LoGra, FactGraSS, KNN-Shapley
    traker       TRAK
    kronfluence  K-FAC, EK-FAC

A request has the form "method|hyperparameter", for example "LiSSA|0.003" (damping), "TRAK|128,100" (projection dimension and
regularization), "KNN-Shapley|3" (number of neighbors) or "TracIn". The scores estimate the change of the output when the training
example is added. The module runs in the environment of requirements_packages.txt. The function `scores` calls it from the main scripts.
"""
import contextlib
import io
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.environ.get("PACKAGES_PYTHON", "python3")
DAMPED = ("Influence, full Hessian", "Influence, conjugate gradient", "Arnoldi influence", "DataInf", "LiSSA")
FACTORED, PROJECTED = ("EK-FAC", "K-FAC"), ("LoGra", "FactGraSS")
OTHER = ("TracIn", "Gradient cosine", "Gradient dot product")


def scores(net, X, y, requests):
    """Scores for a multilayer perceptron of networks.py. Returns {request: examples x outputs}."""
    folder = tempfile.mkdtemp()
    th, checkpoints = net.start.copy(), []
    for _ in range(10):
        th = net.train(start=th, steps=net.steps // 10)
        checkpoints.append(th)
    ensemble = [net.train(seed=9000 + i) for i in range(5)]
    np.savez(f"{folder}/in.npz", X=net.X, y=net.y, X_test=X, y_test=y, sizes=net.sizes, relu=net.activation, step_size=net.step_size, weight_decay=net.weight_decay,
             th=net.train(), checkpoints=np.array(checkpoints), ensemble=np.array(ensemble), requests=np.array(sorted(requests)))
    r = subprocess.run([PYTHON, f"{HERE}/package_methods.py", f"{folder}/in.npz", f"{folder}/out.npz"], capture_output=True, text=True, cwd=folder)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    out = np.load(f"{folder}/out.npz")
    shutil.rmtree(folder)
    return {str(k): np.nan_to_num(a.astype(float)) for k, a in zip(out["names"], out["scores"])}


def loss(output, y, classes):
    from torch import nn
    if classes == 1:
        return nn.functional.binary_cross_entropy_with_logits(output.squeeze(-1), y)
    return nn.functional.cross_entropy(output, y)


def target(output, y, classes):
    """Logit of the class with label 1 for two classes, otherwise the margin of the correct class."""
    import torch
    if classes == 1:
        return output.squeeze(-1).sum()
    k = y[..., None] == torch.arange(classes)
    return ((output * k).sum(-1) - torch.logsumexp(output.masked_fill(k, -1e9), -1)).sum()


def compute(make, state, checkpoints, ensemble, X, y, X_test, y_test, classes, step_size, weight_decay, requests):
    """make() returns a torch module; state, checkpoints and ensemble are state dictionaries of the trained network, of the network at equally
    spaced times during training, and of networks with other starting parameters."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from dattri.algorithm.data_shapley import KNNShapleyAttributor
    from dattri.algorithm.factgrass import FactGraSSAttributor
    from dattri.algorithm.influence_function import (IFAttributorArnoldi, IFAttributorCG, IFAttributorDataInf, IFAttributorExplicit,
                                                     IFAttributorLiSSA)
    from dattri.algorithm.logra import LoGraAttributor
    from dattri.algorithm.rps import RPSAttributor
    from dattri.algorithm.tracin import TracInAttributor
    from dattri.task import AttributionTask
    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    n, label = len(X), torch.float32 if classes == 1 else torch.long
    A, B = torch.tensor(X, dtype=torch.float32), torch.tensor(X_test, dtype=torch.float32)
    a, b = torch.tensor(y, dtype=label), torch.tensor(y_test, dtype=label)
    train = lambda size=n: DataLoader(TensorDataset(A, a), batch_size=size, shuffle=False)
    test = lambda: DataLoader(TensorDataset(B, b), batch_size=len(B), shuffle=False)
    model = make()
    model.load_state_dict(state)
    out, wanted = {}, {}
    for r in requests:
        method, _, value = r.partition("|")
        wanted.setdefault(method, []).append(value)
    values = lambda methods: sorted({float(v) for m in methods for v in wanted.get(m, [])})

    def store(request, function):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            v = function()
        out[request] = np.asarray(v.detach() if torch.is_tensor(v) else v, np.float64).reshape(n, len(X_test))

    def request(method, value):
        return next((f"{method}|{v}" for v in wanted.get(method, []) if v and float(v) == value), None)

    def on_batches(function):
        """The package calls the function for batches and for single examples."""
        def g(params, data):
            x, t = data
            t = t.long() if classes > 1 else t
            if t.ndim == 0:
                x, t = x.unsqueeze(0), t.unsqueeze(0)
            return function(torch.func.functional_call(model, params, (x,)), t, classes)
        return g

    task = lambda states: AttributionTask(loss_func=on_batches(loss), model=model, checkpoints=states, target_func=on_batches(target))

    # influence functions and DataInf
    def damped(cls, **kw):
        attributor = cls(task=task([state]), device="cpu", **kw)
        attributor.cache(train())
        with torch.no_grad():
            return -attributor.attribute(train(), test())
    classes_of = {"Influence, full Hessian": (IFAttributorExplicit, lambda d: dict(regularization=d)),
                  "Influence, conjugate gradient": (IFAttributorCG, lambda d: dict(regularization=d, max_iter=50)),
                  "Arnoldi influence": (IFAttributorArnoldi, lambda d: dict(regularization=d, proj_dim=50, max_iter=100)),
                  "DataInf": (IFAttributorDataInf, lambda d: dict(regularization=d)),
                  "LiSSA": (IFAttributorLiSSA, lambda d: dict(batch_size=64, num_repeat=1, recursion_depth=300, damping=d, scaling=10.0))}
    for d in values(DAMPED):
        for m in DAMPED:
            if request(m, d):
                cls, kw = classes_of[m]
                store(request(m, d), lambda: damped(cls, **kw(d)))

    # TracIn and gradient similarity
    def products(normalized, states):
        attributor = TracInAttributor(task=task(states), weight_list=torch.ones(len(states)) * step_size, normalized_grad=normalized, device="cpu", projector_kwargs=None)
        attributor.projector_kwargs = None
        with torch.no_grad():
            return -attributor.attribute(train(), test())
    for m, normalized, states in zip(OTHER, (False, True, False), (checkpoints, [state], [state])):
        if m in wanted:
            store(m, lambda: products(normalized, states))

    # K-FAC and EK-FAC
    def factored(strategy, d):
        from kronfluence.analyzer import Analyzer, prepare_model
        from kronfluence.arguments import FactorArguments, ScoreArguments
        from kronfluence.task import Task

        class Classification(Task):
            def compute_train_loss(self, batch, model, sample=False):
                o, y_ = model(batch[0]), batch[1]
                if sample:
                    with torch.no_grad():
                        y_ = torch.bernoulli(torch.sigmoid(o.squeeze(-1))) if classes == 1 else torch.multinomial(torch.softmax(o, -1), 1).flatten()
                return loss(o, y_, classes) * len(y_)

            def compute_measurement(self, batch, model):
                return target(model(batch[0]), batch[1], classes)
        folder, t = tempfile.mkdtemp(), Classification()
        try:
            m = make()
            m.load_state_dict(state)
            analyzer = Analyzer(analysis_name="analysis", model=prepare_model(m, t), task=t, cpu=True, output_dir=folder, disable_tqdm=True, disable_model_save=True)
            torch.manual_seed(0)
            analyzer.fit_all_factors("factors", TensorDataset(A, a), per_device_batch_size=n, factor_args=FactorArguments(strategy=strategy), overwrite_output_dir=True)
            analyzer.compute_pairwise_scores("scores", "factors", TensorDataset(B, b), TensorDataset(A, a), per_device_query_batch_size=len(B), per_device_train_batch_size=n,
                                             score_args=ScoreArguments(damping_factor=d), overwrite_output_dir=True)
            return -analyzer.load_pairwise_scores("scores")["all_modules"].T
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    for d in values(FACTORED):
        for m, strategy in zip(FACTORED, ("ekfac", "kfac")):
            if request(m, d):
                store(request(m, d), lambda: factored(strategy, d))

    # LoGra and FactGraSS
    class Batched(nn.Module):
        """Accepts single examples and returns the target in the form that the package expects while the test gradients are computed."""

        def __init__(self, net):
            super().__init__()
            self.net, self.query = net, None

        def forward(self, x):
            o = self.net(x if x.dim() > 1 else x.unsqueeze(0))
            if self.query is None:
                return o
            from types import SimpleNamespace
            return SimpleNamespace(loss=target(o, *self.query))

    def projected(cls, d, **kw):
        w = Batched(make())
        w.net.load_state_dict(state)
        t = AttributionTask(loss_func=lambda m, x, device: loss(m(x[0]), x[1], classes) * len(x[1]), model=w, checkpoints=[w.state_dict()],
                            target_func=lambda m, x, device: target(m(x[0]), x[1], classes))
        attributor = cls(task=t, hessian="eFIM", damping=d, device="cpu", proj_dim=256, **kw)
        attributor.cache(train(100))
        w.query = (b, classes)
        return -attributor.attribute(train(100), test())
    for d in values(PROJECTED):
        for m, cls, kw in zip(PROJECTED, (LoGraAttributor, FactGraSSAttributor), ({}, dict(blowup_factor=4))):
            if request(m, d):
                store(request(m, d), lambda: projected(cls, d, **kw))

    # TRAK
    def signed(v):
        """Scores for the margin of the given label are converted into scores for the logit of the class with label 1."""
        return v if classes > 1 else v * (2 * np.asarray(y_test) - 1)[None]

    def trak(dimension, regularization):
        from trak import TRAKer
        from trak.modelout_functions import AbstractModelOutput
        from trak.projectors import BasicProjector, ProjectionType

        class Margin(AbstractModelOutput):
            def __init__(self):
                super().__init__()

            @staticmethod
            def get_output(m, w, buffers, x, y_):
                o = torch.func.functional_call(m, (w, buffers), x.unsqueeze(0))
                return (2 * y_ - 1) * o.squeeze() if classes == 1 else target(o, y_.unsqueeze(0), classes)

            def get_out_to_loss_grad(self, m, w, buffers, batch):
                o = torch.func.functional_call(m, (w, buffers), batch[0])
                if classes == 1:
                    return (1 - torch.sigmoid((2 * batch[1] - 1) * o.squeeze(-1))).clone().detach().unsqueeze(-1)
                return (1 - torch.softmax(o, -1)[torch.arange(len(o)), batch[1]]).clone().detach().unsqueeze(-1)
        folder = tempfile.mkdtemp()
        try:
            m = make()
            projector = BasicProjector(grad_dim=sum(p.numel() for p in m.parameters()), proj_dim=dimension, seed=0, proj_type=ProjectionType.normal, device="cpu", dtype=torch.float32)
            t = TRAKer(model=m, task=Margin(), train_set_size=n, save_dir=folder, device="cpu", projector=projector, proj_dim=dimension, use_half_precision=False,
                       logging_level=logging.CRITICAL, lambda_reg=regularization)
            for i, s in enumerate(ensemble):
                t.load_checkpoint(s, model_id=i)
                t.featurize(batch=[A, a], num_samples=n)
            t.finalize_features()
            for i, s in enumerate(ensemble):
                t.start_scoring_checkpoint(exp_name="test", checkpoint=s, model_id=i, num_targets=len(X_test))
                t.score(batch=[B, b], num_samples=len(X_test))
            return signed(np.asarray(t.finalize_scores(exp_name="test")))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    for v in wanted.get("TRAK", []):
        dimension, regularization = v.split(",")
        store(f"TRAK|{v}", lambda: trak(int(dimension), float(regularization)))

    # representer points of the last layer
    def representer():
        m = make()
        m.load_state_dict(state)

        class LastLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(*list(m.children())[:-1])
                self.head = list(m.children())[-1]

            def forward(self, x):
                return self.head(self.body(x))
        w = LastLayer()
        f = lambda o, y_: nn.functional.binary_cross_entropy_with_logits(o.reshape(-1), y_.reshape(-1).float())
        attributor = RPSAttributor(task=AttributionTask(loss_func=f, model=w, checkpoints=[w.state_dict()], target_func=f), final_linear_layer_name="head",
                                   l2_strength=weight_decay, epoch=500, device="cpu")
        attributor.cache(train())
        return attributor.attribute(train(), test())
    if "Representer points" in wanted:
        store("Representer points", representer)

    # KNN-Shapley
    def knn(neighbors):
        def vectors(v):
            """Images are flattened, and messages are represented by the mean of their word vectors."""
            v = v[0]
            return (v[..., :-1] * v[..., -1:]).sum(1) / v[..., -1:].sum(1).clamp_min(1) if v.ndim == 3 else v.flatten(1)
        attributor = KNNShapleyAttributor(k_neighbors=neighbors, distance_func=lambda p, q: torch.cdist(vectors(p), vectors(q)))
        v = np.asarray(attributor.attribute(train(), test()))
        return signed(v.T if v.shape[0] == len(X_test) else v)
    for v in wanted.get("KNN-Shapley", []):
        store(f"KNN-Shapley|{v}", lambda: knn(int(v)))
    return out


def influence_gauss_newton(model, X, y, X_test, y_test, classes, weight_decay, damping):
    """Influence functions with the Gauss-Newton matrix for a torch module. Returns {damping: examples x outputs}."""
    import torch

    def jacobian(Z):
        P = {k: v.detach() for k, v in model.named_parameters()}
        f = lambda p, x: torch.func.functional_call(model, p, (x.unsqueeze(0),))[0]
        J = torch.func.vmap(torch.func.jacrev(f), in_dims=(None, 0), chunk_size=64)(P, Z)
        return torch.cat([j.reshape(len(Z), classes, -1) for j in J.values()], -1)
    with torch.no_grad():
        o, o_test = model(X), model(X_test)
    J, T = jacobian(X), jacobian(X_test)
    n, p = len(X), J.shape[-1]
    if classes == 1:
        q = torch.sigmoid(o[:, 0])
        G = J[:, 0] * (q - y)[:, None]
        H = (J[:, 0] * (q * (1 - q))[:, None]).T @ J[:, 0] / n
        T = T[:, 0]
    else:
        q = torch.softmax(o, -1)
        G = torch.einsum("ncp,nc->np", J, q - torch.nn.functional.one_hot(y, classes))
        R = J - torch.einsum("ncp,nc->np", J, q)[:, None]
        R = (R * q.sqrt()[..., None]).reshape(-1, p)
        H = R.T @ R / n
        k = torch.nn.functional.one_hot(y_test, classes).bool()
        w = torch.softmax(o_test.masked_fill(k, -1e9), -1)
        T = T[k] - torch.einsum("ncp,nc->np", T, w)
    ev, U = torch.linalg.eigh(H.double())
    L, R = G.double() @ U, U.T @ T.double().T
    return {d: (-(L / (ev.clamp_min(0) + weight_decay + d)) @ R / n).numpy() for d in damping}


def _perceptron(sizes, relu):
    from torch import nn
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU() if relu else nn.Tanh()]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


def _state(sizes, th):
    import torch
    out, o = {}, 0
    for l, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        out[f"{2 * l}.weight"] = torch.tensor(np.asarray(th[o:o + a * b]).reshape(a, b).T.copy(), dtype=torch.float32)
        out[f"{2 * l}.bias"] = torch.tensor(np.asarray(th[o + a * b:o + (a + 1) * b]).copy(), dtype=torch.float32)
        o += (a + 1) * b
    return out


if __name__ == "__main__":
    z = np.load(sys.argv[1])
    s = [int(v) for v in z["sizes"]]
    result = compute(lambda: _perceptron(s, bool(z["relu"])), _state(s, z["th"]), [_state(s, t) for t in z["checkpoints"]], [_state(s, t) for t in z["ensemble"]],
                     z["X"], z["y"], z["X_test"], z["y_test"], s[-1], float(z["step_size"]), float(z["weight_decay"]), [str(r) for r in z["requests"]])
    np.savez(sys.argv[2], names=np.array(list(result)), scores=np.stack(list(result.values())).astype(np.float32))
