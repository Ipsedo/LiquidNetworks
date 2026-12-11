# Plan — brain_activity KL loss on logits

## Status

`validated` — 2026-12-11. Decided by the developer: the `brain_activity` loss is
$KL(q \,\|\, \operatorname{softmax} z)$ (answer « KL(q ‖ softmax z) » to the G3 question offering KL or
soft cross-entropy). Not decided: nothing else.

## Why

- `_LOSS_DICT[TaskType.BRAIN_ACTIVITY] = cross_entropy` (`networks/__init__.py`), and
  `cross_entropy` (`networks/losses.py`) asserts `len(targets.size()) == 1`, added by `180b7bf`
  (2025-08-28, bfrb work). `brain_activity` targets are vote distributions `(B, 6)` float summing
  to 1 (`notebooks/extract_human_brain_activity_eegs.ipynb`) ⟹ `AssertionError` on the first
  batch of any `train` or `predict` since `180b7bf`. Reproduced 2026-12-11 on a synthetic
  `(4, 6)` batch.
- History: `kl_div` from `84a29fd` (2025-08-23) to `be13b40` (2025-08-24), then `cross_entropy`
  (torch accepts probability targets, so it ran) until the assert broke it.
- The assert is right for hard-label tasks; the cause is a hard-label loss mapped to a
  soft-target task. Removing the assert would be a patch (M6).

## Design

```mermaid
flowchart LR
    Q["targets q (B, 6), sum 1"] --> K
    Z["head logits z (B, 6)"] --> LS["log_softmax(z)"] --> K["kl_div: sum_c KL terms, (B,)"] --> R["_reduce sum / batchmean"]
```

Legend: rectangles = tensors / operations; arrows = data flow, gradient flows back along every
arrow from `R` to `z`.

$$\mathcal{L}_{KL}(z, q) = \sum_{c=1}^{6} q_c \log \frac{q_c}{\operatorname{softmax}(z)_c}, \qquad \nabla_z \mathcal{L}_{KL} = \operatorname{softmax}(z) - q$$

$z$: head logits, $q$: target vote distribution, terms with $q_c = 0$ contribute 0 (`th_f.kl_div`
uses $\operatorname{xlogy}$). Same gradient as the soft cross-entropy, value lower by $H(q)$.

No new function: the existing `losses.kl_div` (imported in `networks/__init__.py`, referenced by
no registry entry) is changed to take logits instead of log-probabilities:

```python
def kl_div(outputs: th.Tensor, targets: th.Tensor, reduction: ReductionType) -> th.Tensor:
    assert len(outputs.size()) == 2
    return _reduce(
        th_f.kl_div(th_f.log_softmax(outputs, dim=-1), targets, reduction="none").sum(dim=1),
        reduction,
    )
```

Fidelity: the paper defines no `brain_activity` head; no deviation from
`docs/ltc_formulation.md`.

## Validated pieces

- **P1 (G3)** 2026-12-11: loss $KL(q \,\|\, \operatorname{softmax} z)$ on logits for
  `brain_activity` (« KL(q ‖ softmax z) »).

## Open pieces

None. Not G1: `kl_div` is referenced only by `networks/__init__.py`.

## Steps

1. `networks/losses.py`: `kl_div` on logits as above. `networks/__init__.py`:
   `TaskType.BRAIN_ACTIVITY: kl_div`.
2. Tests `tests/test_losses.py`: `kl_div` accepts `(B, 6)` soft targets; equals 0 when
   $z = \log q$; equals `SoftClassificationMetric` `kl_div` × B with reduction `sum`.
3. Docs: `docs/decisions.md` row (no public doc lists losses per task, checked 2026-12-11).
4. `final-check`.

## Evaluators

- Unit tests above (decision rule: all pass).
- Smoke (scratchpad, free, < 1 min): `train` 20 steps + `predict` on `ltc_0.pt` with a synthetic
  `brain_activity`-shaped dataset (`(B, T, 20)` inputs, `(B, 6)` soft targets) through
  `BrainActivityLiquidRecurrent`; no exception, no NaN, `valid_loss == valid_kl_div` at the same
  step (to float precision).

## Out of scope

- Unused `soft_cross_entropy`, `kl_div_time_series` in `losses.py`.
- Any training on the real brain activity data (G4, the developer launches it).
