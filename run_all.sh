#!/bin/bash
# All experiments. PACKAGES_PYTHON is the Python interpreter of the environment with requirements_packages.txt.
set -e
cd "$(dirname "$0")/src"
: "${PACKAGES_PYTHON:?Set PACKAGES_PYTHON to the interpreter of the environment with requirements_packages.txt}"
export PACKAGES_PYTHON PYTHONDONTWRITEBYTECODE=1

# hyperparameters from the development data
python hyperparameters.py tabular
python hyperparameters.py sampling
python hyperparameters.py averaged
python hyperparameters.py interactions
"$PACKAGES_PYTHON" hyperparameters.py images_text

# results
python run_benchmark.py
python run_averaged_influence.py
python run_training_variants.py
"$PACKAGES_PYTHON" run_images_text.py
python run_interactions.py
python run_applications.py error_rates
python run_applications.py removal
python run_applications.py label_errors
python run_closed_form.py
python run_spectrum.py
