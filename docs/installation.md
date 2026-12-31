# Installation

The core library uses Python 3.10 or newer, NumPy and SciPy. Use Python 3.11 or newer for the complete tutorial environment.

## Install the development version

From a checkout of [rispace/holmc](https://github.com/rispace/holmc), open the directory containing `pyproject.toml`. Create a separate environment for the new API.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows use `py -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell.

## Choose optional features

| Goal | Command from the checkout |
| --- | --- |
| Compute R-hat, ESS and MCSE | `python -m pip install '.[diagnostics]'` |
| Run the notebooks with plots and diagnostics | `python -m pip install -e '.[notebooks]'` |
| Run the test suite | `python -m pip install -e '.[dev]'` |

For interactive tutorials run `python -m jupyterlab` and open the `notebooks` directory.

## Verify the installation

```python
from importlib.metadata import version
import holmc
from holmc import Langevin

print(version("holmc"))
print(holmc.__file__)
print(Langevin(step_size=0.2, order=3).order)
```

If importing `Langevin` fails, check that your notebook uses the same environment as your terminal. The [0.1 release](migration.md) uses different class names.

Continue to the [quickstart](quickstart.md).
