# Frequency tagging

Frequency tagging estimates how much each training example, or each group of training examples, contributes to the outputs of a neural network. During training, the weight of every example rises and falls at its own frequency. The frequencies in an output then show the individual effects, and the sums and differences of two frequencies show the joint effects of two groups.

## Contents

| File | Content |
|---|---|
| `src/tagging.py` | Tags, spectrum, correction for the response of the network, estimates of individual effects, noise level |
| `src/interactions.py` | Joint effects of groups, reference values from training on all subsets, competing estimators |
| `src/closed_form.py` | Explicit formula for the response of a network to small changes of the weights |
| `src/networks.py` | Networks for tabular data and their training, compiled with `gcc` at the first use |
| `src/image_text.py` | Networks and data for images and text |
| `src/datasets.py` | Download and preparation of the tabular datasets from OpenML |
| `src/attribution.py` | Influence functions with the Gauss-Newton matrix, averaged influence, SOURCE, final-output derivative, sampling methods |
| `src/package_methods.py` | Competing methods from the packages dattri, traker and Kronfluence |
| `src/parallel.py` | Parallel processing |
| `src/hyperparameters.py` | Search for the tuning parameters on the development data |
| `src/run_*.py` | Experiments |
| `run_all.sh` | All experiments in order |

## Requirements

Linux, Python 3.13 and `gcc`. No graphics processor is required.

```bash
pip install -r requirements.txt
python -m venv packages && packages/bin/pip install -r requirements_packages.txt
export PACKAGES_PYTHON=$PWD/packages/bin/python
```

The second environment holds PyTorch and the packages of the competing methods. Frequency tagging on tabular data needs the first environment only.

## Example

The example estimates the effect of 400 training examples on 40 test outputs and compares the estimates with networks trained on random halves of the data. It takes about one minute.

```bash
cd src
python - <<'END'
import numpy as np
from attribution import train_subsets
from datasets import problem
from tagging import mean_lds, tagged_influence

network, X_test, y_test, name = problem(openml_id=1120, seed=300)
influence, record = tagged_influence(network, X_test, total=60000, seed=300)
subsets, outputs = train_subsets(network, X_test, 200, np.random.default_rng(377))
print(name, influence.shape, "LDS", round(mean_lds(influence, subsets, outputs), 3))
END
```

## Experiments

```bash
bash run_all.sh
```

The script first searches for the tuning parameters on the development data and then runs all experiments. The datasets are downloaded at the first use and stored in `data/`, and the results are written to `results/`. The environment variables `TAGGING_DATA` and `TAGGING_RESULTS` select other folders, and `WORKERS` sets the number of parallel processes. Values can differ slightly between processors, because the numerical library OpenBLAS selects its routines by the type of processor and small rounding differences grow during training. Such differences changed the LDS of a single dataset by at most 0.005 and the mean over 20 datasets by less than 0.001. The correlations of `run_closed_form.py` at a modulation depth of 1 changed by up to 0.02. On processors with AVX-512, `export OPENBLAS_CORETYPE=SkylakeX` selects the routines that were used for the comparison of the individual effects.
