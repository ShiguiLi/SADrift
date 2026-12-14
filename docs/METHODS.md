# Methods and implementation scope

The public deterministic default corresponds to the historical **PS01** recipe.
`use_ou=True` corresponds to **PS02**. These internal experiment identifiers are
not configuration choices in the public API. The release contains no independent
archived high-performance variant. Joint/branch alignment remains an internal
component of the verified default.

## Verified SiT Heun stages

Use generation time `t` increasing from 0 to 1, `h=t_next-t`, raw CFG velocity
`v`, and raw clean prediction `d=x+(1-t)v`. Both stages read one frozen joint/
branch data window; only raw observations are committed after finite acceptance.
The model's three-channel CFG and conditional fourth channel are preserved.

For raw-start EMA `m`, first/second lag moments `ell,Q`, define

```text
a_hat = (v-m)/ell
H     = h^2 * a_hat / 2
alpha = strength * [-expm1(-kappa*h)]/(kappa*h)
M     = Q/ell
eta   = strength * h/[3*(M+h)]
E     = x + h*(v+q_start) + alpha*H
Y     = x + h/2*(v+q_start+v_end+q_end)
          + eta*(H - h/2*(v_end-v))
```

The cold interval uses native Heun arithmetic. Subsequent EMA updates are
`m_next=beta*m+(1-beta)*v`, `ell_next=h+beta*ell`,
`Q_next=h^2+beta*(Q+2*h*ell)`; the first EMA is the raw current velocity.
The actual factored tensor operations are retained in the namespaced backend.
Namespace import changes are recorded in `provenance/frozen_sources.json`.

The terminal endpoint is still evaluated for the deterministic stage feedback;
its window correction is zero. No terminal-predictor/Euler replacement is used.
`strength=0` takes an explicit raw-Heun path, preserving multiplication order.

## Optional calibrated local OU

For a nonterminal interval, after the Heun proposal `Y`, use the previous raw
provisional endpoint, Gaussian and actual rounded noise scale to calculate

```text
c_raw = [1 + (1-t)*mean((v-old_v_end)*old_xi)/old_nu]/t
c_hat = clip(c_raw, 1e-4, 4)                # first interval: c_hat=1
tau   = h^3*(1-alpha)*c_hat
gain  = -expm1(-tau/2)
nu    = (1-t_next)*sqrt(-expm1(-tau))
x_next= Y + gain*(1-t_next)*(t_next*v_end-Y) + nu*xi
```

Probe arithmetic is FP64. The noise scale is cast once to the state dtype before
draw/cache use. The private stream seed is `seed+741103+10000019*batch_index`
modulo `2^63-1`. The terminal interval skips probe and Gaussian sampling. Failed
proposals restore the window/EMA/private-generator transaction.

At 20 nodes, total probe clipping was **32.594%** and **33.950%** in the first
two calibration intervals, decreasing to **0.008%** in the last nonterminal
calibration interval. These measurements are recorded in
[evaluation/sit_metrics.json](../evaluation/sit_metrics.json).

Early probe clipping is substantial; the reported scores do not
establish unbiased calibration or statistical superiority of the OU branch.
These stages and the h^3 exposure are framework extensions, not a claim that an
Euler theorem or the paper's original table protocol covers the implementation.
