# Model and sampler interface

The model turns the data and priors into a posterior target. The sampler uses
that target to move a position through parameter space. The same sampler can
therefore work with either regression model, and each model can use any of the
four Langevin orders.

## What a model supplies

After the model binds the data, it supplies an internal target with three
members. Any Python object that supplies them can serve as the target.

| Member | Meaning |
| --- | --- |
| `dimension` | Number of coefficients, including the intercept if present. |
| `scale` | Positive scalar used to convert coefficients to sampler coordinates. |
| `gradient(x)` | Gradient of the negative log posterior in sampler coordinates. Takes shape `(d,)` or `(n_points, d)` and returns the same shape. |

Rows in a batch are separate evaluation points. Orders 3 and 4 evaluate the
gradient at more than one quadrature point during a transition. For a single
chain, the sampler's state is shaped `(order, d)`. Those rows hold position
and auxiliary velocities. The kernel determines which positions it passes to
the gradient.

## Where the scaling happens

Let $U(\theta)$ be the negative log posterior in coefficient units. Following
the draft implementation, the target works with $x=s\theta$, where $s$ is its
scale. The chain rule gives

$$
\nabla_x U(x/s)=s^{-1}\nabla_\theta U(x/s).
$$

The model computes that gradient. The sampling loop multiplies the initial
coefficient vector by $s$ and divides each retained position by $s$. The
transition kernel receives the gradient callable and works entirely in scaled
coordinates. The loop does these conversions once per initial or saved
position. This scaling is separate from any preprocessing of the predictors.

## First model to implement

Use Gaussian linear regression with independent zero-mean Gaussian priors and
known observation noise. Let $Q$ be the posterior precision and $b$ the linear
term you computed in the posterior-parameters exercise.

$$
U(\theta)=\tfrac12\theta^\top Q\theta-b^\top\theta+\text{constant}.
$$

Set $s=\sqrt{\lambda_{\max}(Q)}$. The scaled gradient is
$Qx/s^2-b/s$. For NumPy inputs with coefficients along the last axis, the
formula `x @ (precision / scale**2) - linear_term / scale` works for a vector
and for a batch because the precision is symmetric. Computing the gradient
needs no posterior covariance.

The three-observation exercise gives $Q=\\operatorname{diag}(4,3)$, $b=(3,4)$
and $s=2$. Use these values to check the first implementation.

| Scaled position | Expected gradient |
| --- | --- |
| `[0, 0]` | `[-1.5, -2]` |
| `[2, 4]` | `[0.5, 1]` |
| `[[0, 0], [2, 4]]` | `[[-1.5, -2], [0.5, 1]]` |
| `[1.5, 8/3]` | `[0, 0]` up to rounding, since this is the scaled posterior mean |

The first implementation belongs in `src/holmc/linear.py`. The target
interface stays internal while we connect the first model and sampler.
