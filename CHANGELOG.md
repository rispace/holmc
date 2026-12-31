# Change log

## 0.2.0.dev0 — unreleased

* Checked orders three and four against the explicit regression updates and
  moved the higher-order transition construction into one shared module.
* Added configurable friction, standard-normal velocity starts and opt-in
  observation mini-batches for orders one through four. Existing defaults
  remain unchanged. Stochastic gradients are experimental.
* Exposed both regression targets and added validation for designs, labels,
  sampling parameters and initialization.
* Added the experiment command, five study cases, independent reference checks,
  cost comparisons and six reproducible figures.
* Updated the model guide and tutorials, added a mini-batch notebook and
  separated optional dependencies from the core installation.
* Added regression, algorithm and CLI tests, a build workflow and the MIT license.
