# HOLMC

HOLMC is a Python package in development for Bayesian linear and logistic
regression with Langevin dynamics of orders 1 through 4. This development
version currently provides the importable package only.

## Local development

From the project root, run these commands on macOS or Linux with Python 3.10
or newer. The virtual environment stays outside the synced project folder.

```sh
python3 -m venv "$HOME/.venvs/holmc-dev"
source "$HOME/.venvs/holmc-dev/bin/activate"
python -m pip install -e .
python -c "import holmc; print(holmc.__file__)"
```

The printed path should end in `src/holmc/__init__.py`. The editable install
lets a new Python process pick up changes under `src/holmc` immediately.
