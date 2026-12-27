# LTC formulation — paper and implementation

Audience: Claude. Normative reference for every formulation question (G3) and every claim of
fidelity. Paper: R. Hasani, M. Lechner, A. Amini, D. Rus, R. Grosu, « Liquid Time-constant
Networks », AAAI 2021 (arXiv:2006.04439). Verify a code fact below at the relevant commit before
relying on it; a change of the cell updates this file in the same commit.

## Paper

State $x(t) \in \mathbb{R}^N$ ($N$ = `--neuron-number`), input $I(t) \in \mathbb{R}^M$, time
constant $\tau \in \mathbb{R}^N_{>0}$, bias vector $A \in \mathbb{R}^N$, $f$ a neural network with
parameters $\theta$:

$$\frac{dx(t)}{dt} = -\Big[\frac{1}{\tau} + f\big(x(t), I(t), t, \theta\big)\Big] \odot x(t) + f\big(x(t), I(t), t, \theta\big) \odot A$$

The effective (liquid) time constant is $\tau_{sys} = \tau / (1 + \tau f)$.

**Fused solver** (explicit Euler on the linear part, implicit on the $x$ factor), step $\Delta t$:

$$x(t+\Delta t) = \frac{x(t) + \Delta t\, f\big(x(t), I(t), t, \theta\big) \odot A}{1 + \Delta t\,\big(1/\tau + f(x(t), I(t), t, \theta)\big)}$$

applied $L$ times per input sample (unfolding), $I$ held constant over the $L$ sub-steps.

**Stability results** (Theorems 1–2), derived for $f$ positive and bounded, $f \in [0, W]$
(sigmoid in the paper):

$$\frac{\tau_i}{1 + \tau_i W_i} \le \tau_{sys,i} \le \tau_i, \qquad \min(0, A_i^{min}) \le x_i(t) \le \max(0, A_i^{max})$$

Training in the paper: backpropagation through time over the unrolled solver.

Paper results: not recorded yet. A comparison to the paper's numbers first records here the
table, dataset, split, metric definition and value it relies on.

## Implementation (`networks/liquid_cell.py`, `networks/abstract_recurent.py`)

| piece | paper | code |
|---|---|---|
| $f$ | neural network $f(x, I, t, \theta)$ | $f = \varphi(W_r x + W I + b)$, one dense layer per neuron (`CellModel`); $\varphi$ = `--activation-function`; no explicit $t$ |
| $f$ init | — | $W, W_r \sim \mathcal{N}(0, 0.1^2)$, $b = 0$ |
| $\tau$ | $\tau > 0$ | $\tau = \operatorname{softplus}(\rho) + 10^{-3}$, $\rho$ learned, init $0$ ⟹ $\tau_0 = \ln 2 + 10^{-3}$ |
| $A$ | learned | learned, shape $(1, N)$, init $1$ |
| solver | fused, $L$ unfolds of $\Delta t$ | fused, $L$ = `--unfolding-steps` sub-steps of $\Delta t_{b,k} / L$, $\Delta t_{b,k}$ = time since the previous input of sequence $b$, from the dataset |
| $x(0)$ | — | $x(0) \sim \mathcal{N}(0, 0.1^2)$ i.i.d., drawn at every forward, training **and** evaluation |
| time | irregular $\Delta t$ possible | per-step $\Delta t \in \mathbb{R}^{B \times T}_{\ge 0}$ in nominal sampling periods of the dataset: from timestamps when the data has them (`household_power`), else $1$; first step $1$; padded steps $0$ (exact identity); strided conv encoder sums $\Delta t$ over its stride window; CLS step $1$ |
| readout | task dependent | `AbstractLiquidRecurrent` hooks: `_process_input` (encoder), `_output_processing` (per-step head), `_sequence_processing` (all steps / last step) |

## Deviations and their consequences (facts, not remedies)

- **Sign of $f$.** With $\varphi \in \{$sigmoid, relu$\}$, $f \ge 0$: the denominator
  $1 + \Delta t'(1/\tau + f) > 1$ ($\Delta t' = \Delta t / L > 0$) and Theorems 1–2 apply when $\varphi$
  is also bounded (sigmoid). With $\varphi \in \{$tanh, hard_tanh, mish, gelu, leaky_relu$\}$, $f$
  can be negative: the paper's bounds do not apply; the denominator stays positive when
  $f \ge -m$ with $\Delta t'\,(m - 1/\tau) < 1$ (tanh, hard_tanh: $m = 1$; mish: $m \approx 0.31$;
  gelu: $m \approx 0.17$), and has no positive lower bound with leaky_relu.
- **Time unit**: $\Delta t$, hence $\tau$, is in nominal sampling periods of each dataset, not
  seconds; $\tau$ learned on one dataset is not comparable in seconds to $\tau$ on another.
- **Random initial state at evaluation**: $x(0)$ is drawn at evaluation too; `predict` fixes the
  seed (`--seed`), so two runs with the same seed, batch size and data agree and two seeds differ. An
  evaluation verdict states its spread over several seeds.
- **$\tau$ floor** $10^{-3}$: a positivity reparametrisation plus an epsilon (`softplus for tau +
  eps`); the epsilon is a floor in the sense of M6 — recorded here, not to be extended.
- **Per-neuron dense $f$** instead of the authors' reference code (`ncps` `LTCCell`), which uses
  a conductance-based form (per-synapse sigmoids, reversal potentials, leak, membrane capacitance):
  a claim of fidelity to the *reference code* is not a claim of fidelity to the *paper equation*;
  name which one.
- **Encoders and heads** (`networks/recurrents/`) are this repo's: causal CNN + learned CLS token
  (brain_activity), 2-D CNN on ToF grids + CLS token (bfrb), attention pooling over
  time (bfrb_features), linear readout with identity /
  softmax / sigmoid / softplus (variants). None comes from the paper. Attention pooling:
  $w_t = \Delta t_t e^{s_t} / \sum_k \Delta t_k e^{s_k}$, $s_t$ the score of state $t$ (padded steps
  weigh 0). Norms: `LayerNorm` per time step in the causal CNN (causality holds), `GroupNorm(1, C)`
  on each grid ($1 \times 1$ last map: one group per channel would output 0).
- **Input standardisation** (`household_power`): $\hat x_c = (x_c - \mu_c) / \sigma_c$, constants
  computed on the full UCI file, validation period included.
