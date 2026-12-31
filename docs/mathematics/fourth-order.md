# Fourth-order HOLMC

Stack $x,v_1,v_2,v_3$ as a $4\times d$ state. First evaluate $G_i=f(x+t_iv_1)$ at the [two nodes](langevin-dynamics.md#higher-orders).

## Refine the positions

Interpolate the two gradients by a line $p+tq$.

$$
q=\frac{G_2-G_1}{t_2-t_1},\qquad p=G_1-t_1q.
$$

For an affine gradient $f(x)=Ax-b$, this gives $p=f(x)$ and $q=Av_1$ exactly. For logistic regression the line approximates the gradient along the initial path.

$$
T_i=x+t_iv_1+\frac{t_i^2}{2}(\gamma v_2-p)
+\frac{t_i^3}{6}\bigl(\gamma^2(v_3-v_1)-q\bigr).
$$

## Complete the step

Evaluate $H_i=f(T_i)$ together, draw a fresh standard normal matrix $E_4\in\mathbb R^{4\times d}$ and set

$$
S^+=R_4S+W_{4,2}G+W_{4,3}H+D_4E_4.
$$

The second pair depends on the first. This gives four gradient points in two successive rounds.

```python
import numpy as np
from holmc.kernels import make_kernel

requests = []


def gradient(x):
    requests.append(x.shape)
    return x


step = make_kernel(4, 0.2).bind_gradient(gradient)
rng = np.random.default_rng(7)
state = rng.normal(size=(4, 5))
state = step(state, rng.normal(size=state.shape))
assert requests == [(2, 5), (2, 5)]
```
