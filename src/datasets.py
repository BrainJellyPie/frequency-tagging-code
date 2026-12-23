"""Tabular datasets from OpenML and the random samples used for training and testing."""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from networks import Network

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("TAGGING_DATA", os.path.join(HERE, "..", "data"))
RESULTS = os.environ.get("TAGGING_RESULTS", os.path.join(HERE, "..", "results"))

DEVELOPMENT = [1489, 1120, 1494, 151, 40701, 1462, 1590, 42477, 37, 1510, 1480, 31]     # OpenML identifiers of the datasets with development data
HELD_OUT = [44, 1461, 41150, 45026, 1067, 846, 1464, 823]                               # held-out datasets, without development data
SAMPLES = (300, 301, 302)                                                               # random seeds of the evaluation data
SAMPLES_DEVELOPMENT = (50, 51)                                                          # random seeds of the development data

IDENTIFIERS = {1120: ["ID"], 42477: ["id"], 40701: ["phone_number"]}      # identifier columns, which are removed


def download(openml_id):
    """Table and description of a dataset; files are stored in the folder DATA."""
    os.makedirs(DATA, exist_ok=True)
    table, info = f"{DATA}/{openml_id}.parquet", f"{DATA}/{openml_id}.json"
    if not (os.path.exists(table) and os.path.exists(info)):
        url = f"https://www.openml.org/api/v1/json/data/{openml_id}"
        d = json.load(urllib.request.urlopen(url, timeout=60))["data_set_description"]
        url = d.get("parquet_url") or f"https://data.openml.org/datasets/{int(openml_id) // 10000:04d}/{int(openml_id):04d}/dataset_{openml_id}.pq"
        with open(table, "wb") as f:
            f.write(urllib.request.urlopen(url.replace("http://", "https://"), timeout=180).read())
        with open(info, "w") as f:
            json.dump({"name": d["name"], "target": d.get("default_target_attribute"), "version": d.get("version")}, f)
    frame = pd.read_parquet(table)
    drop = [c for c in IDENTIFIERS.get(int(openml_id), []) if c in frame.columns]
    with open(info) as f:
        return frame.drop(columns=drop), json.load(f)


def load(openml_id, max_rows=8000, max_indicators=12):
    """Numerical inputs, binary labels and the name of a dataset."""
    frame, info = download(openml_id)
    target = info["target"]
    frame = frame.dropna(subset=[target])
    if len(frame) > max_rows:
        frame = frame.sample(max_rows, random_state=0)
    y = frame[target]
    frame = frame.drop(columns=[target])
    columns = []
    for c in frame.columns:
        s = frame[c]
        if s.dtype.name in ("category", "object", "string", "bool", "str") or not pd.api.types.is_numeric_dtype(s):
            k = s.astype(str)
            number = pd.to_numeric(k, errors="coerce")
            if number.notna().mean() > 0.95 and number.nunique() > 2:       # numbers stored as text
                columns.append(number.fillna(number.median()).to_numpy(float))
                continue
            counts = k.value_counts()
            if len(counts) == 2:
                columns.append((k == counts.index[0]).to_numpy(float))
            elif len(counts) <= max_indicators:
                columns.extend((k == u).to_numpy(float) for u in counts.index)
            else:
                columns.append(k.map(counts).to_numpy(float))
        else:
            a = s.to_numpy(float)
            columns.append(np.where(np.isfinite(a), a, np.nanmedian(a)))
    X = np.stack(columns, 1)
    X = X[:, X.std(0) > 0]
    levels = sorted(y.astype(str).unique())
    return X, (y.astype(str) == levels[1]).to_numpy(float), info["name"]


def problem(openml_id, seed, n=400, n_test=40, hidden=16, weight_decay=2e-3, steps=1500):
    """Random sample of a dataset: a network with its training examples, the test inputs, the test labels and the name."""
    X, y, name = load(openml_id)
    rng = np.random.default_rng(seed * 1000 + openml_id)
    X = np.clip((X - X.mean(0)) / X.std(0), -4, 4)
    if X.shape[1] > 20:
        U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
        X = U[:, :20] * S[:20] / np.sqrt(len(X))
        X = X / X.std(0).mean()
    p = rng.permutation(len(X))
    train, test = p[:n], p[n:n + n_test]
    return Network(X[train], y[train], (hidden,), weight_decay=weight_decay, steps=steps, seed=seed), X[test], y[test], name


def save(name, content):
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/{name}.json", "w") as f:
        json.dump(content, f)


def read(name):
    with open(f"{RESULTS}/{name}.json") as f:
        return json.load(f)
