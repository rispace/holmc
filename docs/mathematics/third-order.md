# Third-order HOLMC

Order three keeps the position $x$ and two velocities $v_1,v_2$. Stack these as a $3\times d$ state. At the [two nodes](langevin-dynamics.md#higher-orders), form the gradient rows $G_i=f(x+t_iv_1)$.

## Complete the step

Draw $E_3\in\mathbb R^{3\times d}$ with independent standard normal entries. The entire update is

$$
S^+=R_3 S+W_{3,2}G+D_3 E_3.
$$

The second velocity enters through $R_3S$. Both gradients depend on the current position and first velocity, so a single round suffices. The first row of $S^+$ contains the next scaled position.

## Inspect the gradient calls

For a standard Gaussian target the scaled gradient is the identity. The following example records the shape of each gradient request.

```python
import numpy as np
from holmc.kernels import make_kernel

requests = []


def gradient(x):
    requests.append(x.shape)
    return x


step = make_kernel(3, 0.2).bind_gradient(gradient)
rng = np.random.default_rng(7)
state = rng.normal(size=(3, 5))
state = step(state, rng.normal(size=state.shape))
assert requests == [(2, 5)]
```

Compare the [refined gradient pair in order four](fourth-order.md).
