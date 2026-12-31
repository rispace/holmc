# Model and sampler guide

[Quickstart](quickstart.md)

## Data and parameters

Both models use dense finite arrays `X` of shape `(n, d)` and `y` of shape
`(n,)`. Each coefficient has prior $N(0,\tau^2)$ with
$\tau=$ `prior_sd` (default 1). Supply an intercept column yourself.
Standardize continuous predictors when their ranges differ substantially.
Fit the preprocessing on training data and reuse those parameters for prediction.

* `BayesianLinearRegression(prior_sd=1., noise_sd=1.)` assumes continuous
  responses with independent errors of known standard deviation $\sigma$.
  The posterior precision is $Q=X^\top X/\sigma^2+I/\tau^2$.
* `BayesianLogisticRegression(prior_sd=1.)` accepts binary responses. Its
  class 1 probability at row $r$ is $\operatorname{sigmoid}(r^\top\theta)$.

Models provide `fit(X, y, *, sampler, draws, warmup=0, seed=None, chains=None,
initial_position=None, initial_positions=None)`. Warmup simply discards transitions.
There is no step adaptation or accept/reject stage. Omit `chains` for one chain
with a length-$d$ starting vector. With `chains=c` use `initial_positions` of
shape `(c, d)`. Missing starts default to zero. An integer seed produces
independent child streams for multiple chains.

## Scaling and the two algorithms

The linear bound is $L=\lambda_{\max}(Q)$. Logistic regression uses
$L=\tau^{-2}+\lambda_{\max}(X^\top X)/4$. The sampler holds
$x=\sqrt L\,\theta$ and evaluates $f(x)=\nabla U(x/\sqrt L)/\sqrt L$
for the negative log posterior $U$. An equivalent centered coordinate is
$u=x-\sqrt L\,\theta^\star$. Translating the position and the gradient
argument by this same constant leaves every velocity unchanged. The first
column of the transport matrix preserves the position shift, so the public
sampler can work directly with $x$ and return $x/\sqrt L$ without a mode solve.

Each state $S$ is a $P$ by $d$ matrix whose first row is position. Subsequent rows
are velocities. Write $t_{1,2}=\eta(1\mp1/\sqrt3)/2$ and form the two rows
$G_i=f(x+t_i v_1)$. The code in [the transition module](https://github.com/rispace/holmc/blob/main/src/holmc/_transitions.py)
constructs the transport and gradient weights with matrix exponentials. A
16-node Gauss–Legendre integral and QR factorization give the shared noise factor
$D_P$. At each step $E$ contains independent standard normal entries.

### Order three

Use two velocities. Evaluate $G$ once at the pair of nodes and finish with

$$
S^+=R_3S+W_{3,2}G+D_3E.
$$

The second velocity contributes through $R_3S$. There is no refined pair.

### Order four

Use three velocities. In the centered linear model take $p=Qu/L$ and
$q=Qv_1/L$. The uncentered code uses the equivalent affine gradient through
both nodes. For logistic regression, interpolate the gradients with
$q=(G_2-G_1)/(t_2-t_1)$ and $p=G_1-t_1q$. For both models evaluate

$$
T_i=x+t_i v_1+\tfrac{t_i^2}{2}(\gamma v_2-p)
+\tfrac{t_i^3}{6}\{\gamma^2(v_3-v_1)-q\},\qquad H_i=f(T_i).
$$

Then finish with

$$
S^+=R_4S+W_{4,2}G+W_{4,3}H+D_4E.
$$

[The algorithm tests](https://github.com/rispace/holmc/blob/main/tests/test_kernels.py) check both centered formulas,
the closed-form force weights and the noise covariance at multiple step sizes and friction values.

## Single-step updates

Use `holmc.kernels.make_kernel(order, step_size, friction=None)` to prepare a
transition once. Friction defaults to 2 for order two and 1 for orders three and
four. Omit it for ULA. Provide the gradient of the scaled negative log density.
Orders three and four request two points at once. The function must preserve
the shape of its input.

```python
import numpy as np
from holmc import LogisticRegressionTarget
from holmc.kernels import make_kernel

X = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
target = LogisticRegressionTarget(X, [0, 1, 1])
kernel = make_kernel(order=3, step_size=0.2)
step = kernel.bind_gradient(target.gradient)
rng = np.random.default_rng(8)
state = np.zeros((kernel.order, target.dimension))
state[1:] = rng.standard_normal(state[1:].shape)
draws = []
for k in range(300):
    state = step(state, rng.standard_normal(state.shape))
    if k >= 100:
        draws.append(state[0] / target.scale)
```

To start at a specified coefficient vector, set `state[0] = target.scale * theta`.
For Gaussian targets, `kernel.modes(values)` returns the transition matrices
for a vector of scaled precision eigenvalues. The per-coordinate innovation
covariance is `kernel.noise @ kernel.noise.T`. These quantities let callers
propagate moments without simulating draws. At order two the general kernel
uses a quadrature factor and the high-level sampler uses an analytic Cholesky
factor. Both represent the same covariance up to numerical precision. The
choice of factor can change an individual seeded trajectory.

## Stochastic gradients

Set `batch_size=b` on `Langevin` for any order. The default `None` and $b=n$
use the same full gradient and random stream. For $1\le b<n$ each gradient
round draws a uniform subset $B$ of size $b$ without replacement. For
per-observation negative log likelihood $\ell_i$, the estimate is

$$
\widehat f(x)=\frac{1}{\sqrt L}
\left(\frac{n}{b}\sum_{i\in B}\nabla\ell_i(\theta)
+\frac{\theta}{\tau^2}\right).
$$

Both nodes in one round share a subset. Order four samples again for the
refined pair. At a fixed point this estimate is unbiased. Its extra noise
can change the stationary distribution. Compare smaller steps, larger batches
and several seeds with a full-data run.

Both models hold the design in memory and use a full Gram matrix for scaling.
A linear full gradient costs $O(d^2)$ after setup. A logistic full gradient
costs $O(nd)$. A sampled gradient costs $O(bd)$. Mini-batching can be slower for
linear regression with small $d$. This is an in-memory implementation.

## Results and diagnostics

`RegressionResult.summary(credible_mass=0.95)` returns means, sample standard
deviations, medians and equal-tail limits. With `include_diagnostics=True` the
diagnostics extra requires at least two chains and four retained draws each.
Use much longer chains for inference. Inspect R-hat, bulk and tail ESS and
mean MCSE together, then repeat at a smaller step to check discretization bias.

`predict` gives the posterior mean response or class 1 probability.
`predict_proba` returns both logistic probabilities. The posterior predictive
method simulates one outcome per pooled draw and new row, adding Gaussian
noise or drawing a Bernoulli label. Prediction arrays can be large. Process
new rows in chunks if needed.

## Custom targets

The built-in targets are available as `LinearRegressionTarget` and
`LogisticRegressionTarget`. A custom target needs a positive integer
`dimension`, a positive `scale` and a scaled `gradient` preserving both
`(d,)` and `(2, d)` input shapes. Here is a standard Gaussian example.

```python
from holmc import Langevin


class StandardNormal:
    dimension = 3
    scale = 1.0

    def gradient(self, x):
        return x


draws = Langevin(0.2, order=3).sample(StandardNormal(), draws=500, warmup=100, seed=7)
assert draws.shape == (500, 3)
```

For stochastic sampling also implement `n_observations` and
`batch_gradient(x, indices)` with the appropriate likelihood weighting and prior.
The sampler passes one index array per round. Custom targets control their
own mathematical assumptions and scaling.
