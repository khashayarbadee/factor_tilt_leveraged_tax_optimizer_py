# Implementation and verification record

Version 0.1.0. The original build plan defines stages S0–S15. The integrated implementation was completed locally with the following verified components.

| Stage | Status | Evidence in this repository |
|---|---|---|
| S0 | Complete | Git repository, inherited data/credential ignores, MIT license, pinned dependencies and hygiene tool |
| S1–S3 | Complete | Version-one configuration and CSV adapter, deterministic generator, as-of factor forecasts, risk model and costs |
| S4 | Complete | Long/short lot book, disposal policies and cash/tax ledger |
| S5–S6 | Complete | Single-period constrained QP, daily simulation, CLI, reports and invariants |
| S7–S11 | Complete | Tax-aware relaxation and sign fixing, wash-sale handling, investor types, calibration, liquidation, local UI and paired scenarios |
| S12 | Complete with diagnostic differences recorded | Known-answer tests, four scenario snapshots, data and matched-engine comparison tools, divergent numerical paths documented |
| S13 | Complete with diagnostic differences recorded | Three trials per size/mode, timed shared inputs, outcome-checked benchmark table |
| S14 | Complete | Model and walkthrough, screenshots, editable diagrams, public-repository hygiene and local version history |
| S15 | Optional future research | Grid experiments and longer-horizon extensions |

## Implementation decisions

- The Python CVXPY/Clarabel reference and explicitly assembled sparse OSQP backend are both available. OSQP uses the same variable and row ordering as native C++, enabling paired numerical verification.
- The complete ordered disposal batch is reserved before applying the backward wash rule. Only shares remaining after the disposal are eligible for replacement matching, avoiding unstable cascades from reordering lots during execution.
- The optimizer's conservative lookback flags and two-stage sign heuristic follow the shared mathematical specification. Larger experiments display numerical path differences and failed-hold diagnostics. See [divergence note](docs/divergence_note.md).
- The common CSV contract accepts weekday market calendars with actual holidays. Fixed-share benchmark assumptions and the supported corporate-action scope are described in the model documentation.
- The project was delivered in integrated local commits. Synthetic snapshots are generated current-version regression checks; independently derived numerical expectations are tested separately.
- Publicly tracked files use synthetic examples. Local data, private adapter materials and report outputs are ignored by Git.
- The MIT copyright line was completed for publication.

## Review record

The known-answer tests cover random numbers, synthetic values, the closed-form portfolio solution, tax-aware lot swaps and short covers, lot ordering, holding terms, dividends and forward, partial, backward and short-side wash cases. Full backtests exercise the cash identity, feasibility residuals, determinism, benchmark replication, final liquidation, tracking-error calibration, the six-seed loss sanity experiment and four golden scenario summaries.

The direct OSQP comparisons passed all specified levels on the checked tiny and small synthetic runs using common inputs. Independent Clarabel paths and the larger timing experiments have documented differences. These are research simulations with the model assumptions stated in the documentation.

Review the tax-model assumptions and recorded solver diagnostics before drawing research conclusions.

## Local release verification (2026-12-20)

- Core commit: e2cb52f
- Documentation commit: 37bb811
- Full local pytest suite: 31 passed; additional hygiene and comparison-tool unit tests passed; Ruff check passed.
- Fresh local clone: a new Python 3.13 environment installed the pinned requirements and editable package using the README commands. Fast test suite: 26 passed, 5 extended tests deselected. Synthetic generation, validation and repository hygiene passed.

## Changes after version 0.1.0 (2026-12-20)

- A target that is effectively zero now sells the whole position, so leftover cents can no longer fix a stock to one side.
- New key `exposure.book_rule`, default `required`: the long and short books are held at their set sizes. `ceiling` keeps the earlier behaviour.
- The `lt_only` investor nets short-term gains and losses within each calendar year before any loss is valued at the long-term rate.
- The stage-2 bound check allows for solver rounding.
- The 250/150 example has wider position limits so the book fits the 50-asset synthetic set.
- Scenario snapshots were regenerated for the new behaviour. Two older tests (replication, tracking-error calibration) now set a 100/0 book, because a required short book cannot copy the benchmark.

## Monthly engine (2026-12-20)

- Monthly simulation on a changing stock list with mergers, spin-offs, delistings and special payments in the tax lots.
- Monthly factor risk model (market beta, 12 industries, four style scores, size, size cubed, specific volatility) with no look-ahead.
- A rebalance that is infeasible only because of the turnover limit now lifts that limit and says so (both engines).
- Tests on made-up data: an untaxed passive run reproduces the benchmark, later data does not change earlier trades.
- The monthly engine now reports `limits_check`: the beta band (`exposure.beta_tol`, default 0.05, so 0.95 to 1.05 times the index beta) and the 12-industry limit (`exposure.sector_active_max`, default 5%) at every rebalance, with the largest gap and the number of months outside. Both limits were already in the optimizer; the report and tests are new.
