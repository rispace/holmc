# Langevin dynamics

Let $\pi(\theta)\propto e^{-U(\theta)}$ be the target density. For a gradient Lipschitz bound $L$, the package uses $x=\sqrt L\,\theta$ and $f(x)=\nabla U(x/\sqrt L)/\sqrt L$. Returned samples are in the original units.

## Orders one and two

The unadjusted Langevin algorithm takes the step

$$
x^+=x-\eta f(x)+\sqrt{2\eta}\,\xi,\qquad \xi\sim N(0,I_d).
$$

Kinetic Langevin dynamics introduce a velocity $v$ with friction $\gamma>0$.

$$
dx=v\,dt,\qquad dv=-f(x)\,dt-\gamma v\,dt+\sqrt{2\gamma}\,dB_t.
$$

The order-two update freezes the gradient during a step and integrates the resulting linear system. Its position and velocity noise are correlated.

## Higher orders

Stack position and velocities as rows of $S\in\mathbb R^{P\times d}$. The [third-order](third-order.md) and [fourth-order](fourth-order.md) updates evaluate gradients at two Gauss–Legendre nodes

$$
t_{1,2}=\frac{\eta}{2}(1\mp1/\sqrt3),\qquad G_i=f(x+t_iv_1).
$$

Here $G_i$ denotes the vector stored in row $i$ of $G$. The force-free transport $R_P$ and force weights $W_{P,j}$ are computed from matrix exponentials. The noise factor satisfies, up to quadrature error,

$$
D_PD_P^\top=\int_0^\eta Z_P(t)Z_P(t)^\top\,dt.
$$

The implementation uses a 16-node rule and QR factorization for this integral. Multiply $D_P$ by a fresh matrix of independent standard normals to preserve correlations within each coordinate. See the [scaling and implementation guide](../model-sampler-interface.md).
