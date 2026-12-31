# Change log

## 0.2.1

* Added docstrings to every module, class and function, covering parameters,
  return values, errors and examples. The behavior of the code is unchanged.

## 0.2.0

* Exposed a common single-step kernel interface for orders one through four
  and verified both higher-order updates for linear and logistic regression.
* Added configurable friction, standard-normal velocity starts and opt-in
  observation mini-batches for orders one through four. Existing defaults
  remain unchanged. Stochastic gradients are experimental.
* Exposed both regression targets and added validation for designs, labels,
  sampling parameters and initialization.
* Updated the model guide and tutorials, added a mini-batch notebook and
  separated optional dependencies from the core installation.
* Added regression, algorithm and kernel tests, a build workflow and the MIT license.
