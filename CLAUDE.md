# CLAUDE.md — gps_analysis

Tier-1 **leaf math package** (plan §10.2): trajectory models, robust
detrending, velocity estimation (WLS → colored-noise MLE), deformation-source
inversion (Mogi → Okada → joint GPS+InSAR), GBIS4TS transient detection.
Consolidates `~/work/projects/gps_data_analyses` (`svartsengi-model`,
`detrend-*` family) into small, pure, unit-agnostic, tested functions.

> **Read first:** `../PLAN-postprocessing-revamp.md` — §10.2 (module plan),
> §6 (Phase 1 slice + the explicit NOT-in-Phase-1 list), §13 (risks R2/R6) —
> and `docs/CONSOLIDATION_MAP.md` (source→target harvest map from the
> gps_data_analyses survey + the recorded array-first/naming decisions).

## Hard rules

- **Leaf (R6):** deps are numpy/scipy/gtimes only (geofunc may join, explicitly).
  Never import geo_dataread/gps_parser/tostools/receivers/gps_plot/gps_api.
  Enforced by `tests/test_leaf_guard.py` in CI — keep that test alive.
- **Pure + unit-agnostic (R2):** functions take numeric arrays and callables;
  units, thresholds and I/O are the caller's business. No file reads, no
  logging config, no in-place mutation of inputs.
- **Consolidate, don't reinvent:** harvest from `gps_data_analyses`; golden
  behaviour is defined by the existing scripts until tests say otherwise.

## Module map

`models` · `fitting` · `velocity` · `displacement` · `shared_tau` · `baseline` · `preprocess` · `outliers` · `detrend` · `staged` · `empirical_sigma` · `deformation` · `joint` · `transient` · `network` · `direction` · `recent_step` · `rtk_alarm` · `breaks` · `inverse_velocity`
— fill surfaces in place; don't rename modules without updating plan §10.2
(`preprocess` added by refactor-B slice 2, `joint` by the GPS+InSAR slice,
`outliers` by the outlier-detection slice, `detrend` by the detrend-leaf
slice — flag all four to plan §10.2 at next plan edit).
All math is atomic + referenced per [`docs/MATH_STANDARDS.md`](docs/MATH_STANDARDS.md) (binding).
Shared internal: `_mcmc` — the ONE GBIS Metropolis/annealing/adaptive-step core
(Bagnardi & Hooper 2018 §3; `T_SCHEDULE`, `sensitivity_schedule`, `metropolis`,
`PriorBounds`/`InversionConfig` homes) — `transient` (via fidelity hooks,
**bit-parity preserved**, pinned by `tests/test_mcmc.py`) and `deformation`
(`mogi_invert_bayes`, hook-free) both delegate to it; never re-duplicate the loop.

| Module | Status | Contents |
|---|---|---|
| `models` | ✅ implemented | `linear`/`periodic`/`lineperiodic`, `exp_linear`(+rate), `poly2`(+rate/peak), `heaviside_steps` (known-step term, H(0)=1), `TrajectoryParams` (+ `to_record`/`from_record` JSON-ready per-component serialization — full vector incl. intercept, upper-triangle covariance; the CSV 5-of-6 defect is dead) |
| `detrend` | ✅ implemented (2026-07-14, `docs/DESIGN_live_detrending.md` §0/§2/§5, detrend-leaf slice) | **Stored-parameter detrending — estimate once, apply anywhere**: `estimate_detrend` (**`segments=` union fit domain** — excise a transient and the coseismic step BETWEEN the flanks stays estimable, because the step filter uses the kept-epoch HULL; `max_gap_years` is per segment (on the hull the excision was the largest gap and rejected every union — the blocker), `min_span_years` is summed coverage (⊆ hull, so uniformly stricter); record gains additive `segments`/`segment_gaps` at version 1; §2.2 validity gates → `with_steps` step augmentation → `detect_outliers` BEFORE the fit (BGÓ hard rule) → final clean WLS; `detrend_method` tag `"step_augmented_robust"`/`"plain_wls"`, opaque `frame` passthrough, loud abort degrade), `DetrendEstimate.to_record` (self-contained station record: model code, step epochs, `fitted_at`/`frame`/`record_version`/`borrowed`/`refs` provenance), `trajectory_from_record`/`evaluate_record`/`apply_detrend` (pure apply at ANY epoch incl. future/borrowed-station; frame-mismatch guard; exactly invertible, raw never mutated), `select_terms` (secular/periodic views by coefficient+covariance zeroing; steps stay secular); **`select_record_groups` / `groups=` on `apply_detrend`+`evaluate_record` (2026-10-14)** — the staged vocabulary (`secular` = polynomial WITHOUT steps, `periodic`, `step`, `transient`, via `staged.record_group_mask`), so "rate + seasonals, steps kept" is `groups=("secular","periodic")`; `terms=` keeps its meaning (its `secular` includes steps), giving both raises. gps_plot's `--detrend-terms` uses it. Estimation caller (precompute/config/steps.csv/staleness) + `geo_dataread` delivery = later slices |
| `staged` | ✅ implemented (2026-08-01) | **Fit some terms here, hold others there** — the operator manoeuvre of `detrend-OLAC/detrend_test.py::katlafitlong` made declarative, and `DESIGN_live_detrending.md` §2.6 borrowing implemented rather than specified (both are ONE mechanism, differing only in the held vector's provenance). `fit_held_partition` is the atom: `y′ = y − A_h·v`, drop those columns, `_wls_solve` unchanged. **Covariance is PROPAGATED, not conditional:** `C_cond + K·C_v·Kᵀ` with `K` the WLS regression of held columns on free — Murphy–Topel is NOT needed because for two linear WLS stages on NESTED windows the cross term is *identically zero* (stage 1 fitting free+held jointly makes v̂'s error W-orthogonal to stage-2's columns). Verified 1.2e-11 vs exact propagation; the composed matrix carries −K·C_v off-blocks and is PSD, so it is a real covariance and not a zeroed stand-in. `C_v` MUST be the held block of stage 1's JOINT covariance — nothing downstream can detect otherwise. `estimate_staged` orchestrates a `Stage` plan (composition: the last stage that frees a term owns it, validated before any fitting); `stage_plan`/`stages` serialize additively at `RECORD_VERSION` 1. Measured over 200 realizations: staging wins rate AND seasonal under trend-free flank wander, and **LOSES by 25×** when the contaminant carries a net slope — that boundary is test-pinned. **Apply-only stages (2026-08-26):** a `Stage` with `free=()` + holds takes an apply path — params = the composed held values, zero covariance (nothing invented), `held_covariance="applied"` — representing the fully-borrowed station (ELDC); `fit_held_partition` keeps refusing an all-held mask (it is a fitting primitive; the path goes around it). **Guarded 2026-09-13:** a stage may only reach the apply path by freeing NOTHING — freeing a group the model has no term for now raises (per group, not on the union), because an empty `free_mask` used to select apply and emit a record indistinguishable from a deliberate borrow. Two sibling guards landed with it: a `HeldFromStage` must name a stage that actually frees or holds that group (it composed a zero labelled `"propagated"`), and `record_group_mask` now enforces `record_version` when present plus the `param_names` head against the model (it was the ONE record reader on the borrow path that enforced neither; a version-less record is still tolerated for hand-written input — see `docs/REVIEW_2026-09-13_package.md` §14). `evaluate_group_values` evaluates named secular/periodic coefficients at any epochs via the SAME `Polynomial`/`Seasonal` Term classes that build every design (**fixed 2026-09-13:** its probe was `Polynomial(degree=max(max_degree,1))`, whose names stop at `rate`, so `curvature` raised unless a `poly_m` name was seen first — a degree-2 donor, the ordinary borrow input, always raised; the probe is now the fixed degree-2 named tier and order-independent) — the basis geo_dataread's cross-station borrow re-anchoring stands on |
| `fitting` | ✅ implemented | `fit_components`, `detrend_fit`, `remove_trend`, `reject_outliers` (light exploratory clip — production path is `outliers.detect_outliers`), `with_steps` (step-augmented model factory; linear models keep the closed-form WLS path — **now NESTS**: amplitude numbering continues from the base signature instead of restarting at 1, which used to raise `duplicate parameter name`), design-width validation at the fit (a design whose column count disagrees with the model was silent until it detonated in `remove_trend`) |
| `direction` | ✅ implemented (2026-10-30) | `motion_direction(t, y, σ, start, end, window)` → `Direction` (azimuth ± σ, plunge ± σ (+ down), d ± σ, `significant` = \|d_h\| > 3σ): robust end levels (median; σ = max(formal, 1.2533·1.4826·MAD/√n)), first-order propagation. For gps_plot `--axes motion` / `gpsplot direction` |
| `recent_step` | ✅ implemented (2026-11-01) | **Is a station moving now?** `recent_step(t, y, end, window_days=7)` → `RecentStep`: median of the window's days minus median of the 14 before it (looked for up to 120 days back), σ = 1.2533·σ_day·√(1/n_b+1/n_a), and the rate between their median epochs; `daily_noise` (1.4826·MAD of first differences/√2). For the SEY slope maps (gpsplot map `--short-step`) |
| `breaks` | ✅ implemented (2026-11-15, `../PLAN-ts-quakes.md` Q-T2) | **Where does the rate change?** `rate_breaks(t, y)` → `RateBreaks`: continuous hinge model on weekly bin medians (Hinkley 1971; Muggeo 2003), month-grid candidates ≥ `min_gap` apart (0.5 yr, 2/12 for spans ≤ 3 yr), greedy forward selection + coordinate-descent refinement of all breaks, stop when the BIC (Schwarz 1978) drops < 25 (BGÓ 2026-11-15; weekly medians are not white, 10 over-split VONC). Places breaks only; `segment_edges` gives the spans whose rates the product estimator fits. For `gpsplot ts --rate-segments auto` |
| `rtk_alarm` | ✅ implemented (2026-11-10, `../PLAN-rtk-trigger.md` T1) | **Has an RTK baseline just moved?** `window_offset(t, y, end, window, reference, gap)` → `WindowOffset`: median of the newest window minus median of the reference window before it (the STA/LTA idea of Allen 1978 as RAPiD/REGARD use it on RTK, Ohta et al. 2012, Kawamoto et al. 2017), σ_Δ = 1.2533·s_ref·√(1/n_b+1/n_a) with s_ref the reference window's robust scatter (minute RTK noise is correlated, so not first differences) — a guide only, edges come from quiet data (T4); `robust_scatter` (1.4826·MAD); `alarm_level(value, edges)` = number of edges ≤ \|value\| (0 green … 3 red). Units the caller's |
| `inverse_velocity` | 🧪 trial (2026-11-12, branch `feat/inverse-velocity`, not merged) | **When would an accelerating slope fail?** Prospective inverse-velocity forecast after Leinauer et al. 2023 (doi:10.1038/s43247-023-00909-z), an INDEPENDENT implementation from the paper's Methods (the authors' R tool is GPL/AGPL; its port lives outside the package, `~/gps-data/curation/inverse-velocity`, and `tests/test_inverse_velocity.py` cross-checks against it when present). Atoms: `project_direction`, `regular_grid`, `trailing_mean`/`trailing_slope` (windows less than half full are blank), `onset_criteria`/`find_onset`, `failure_time_fit`, `filter_lag`, `failure_window`; `forecast` → `Forecast` (`flags`, JSON-ready `record`); `forecast_series` (datetime64 + N/E/U + azimuth) and `PRESETS` (daily, daily-long, 8h, rtk, rtk-fast). Added to the paper: the lag correction, and flags (`no_onset`, `no_fit`, `past`, `rising`, `scattered`, `few_windows`, `unconfirmed`) — a step in velocity is flagged, not forecast. Caller: gps_plot `gpsplot invvel` |
| `baseline` | ✅ implemented | `slice_window`, **`slice_windows`** (union of J windows; J=1 is bit-identical to `slice_window` by delegation, which is the back-compat contract), `estimate_offset`/`remove_offset`, `estimate_step_offset` |
| `outliers` | ✅ implemented (2026-07-13, `docs/DESIGN_outlier_detection.md` §3–§4) | **Model-aware detection + signal protection**: atomics `mad_scale`/`qn_scale` (Qn = non-default O(N²) reference, Phase 1.5)/`whiten`/`standardize_robust`/`rolling_median`/`rolling_mad`/`hampel_mask`/`candidate_clusters`/`step_evidence`; `detect_outliers` orchestration — Huber step-augmented fit → global (k_g=5) + windowed-Hampel (k_w=4, time windows) identifiers → §3.4 protection (`PROTECT_FLOOR/RUN/STEP/WINDOW` + elevated-background arm) → conservative iteration with the >f_max **candidate**-fraction abort (all-False flags, loud). Always returns mask + `REASON_*`/`PROTECT_*` bitmasks + `SuspectedEvent` hints + fits; never filters, never mutates. `epoch_policy` per_component (default)/union. §8.3 release gate test-pinned (`tests/test_outliers.py`). **Step-protection repair (2026-07-27, §11):** the NaN arm of the step rule is a POLICY (`protect_on_indeterminate`, default True), not an unreachable branch of `step_evidence_sigma`; a thin flank falls back to the nearest 3 usable samples within `step_flank_max_reach_days` (default 60 d) **only across a genuine data gap** — a candidate-saturated flank (fast transient) stays NaN and keeps protecting; opt-in `step_magnitude_ratio` releases a step protection the excursion dwarfs. Measured +10.8 % flagged over 20 stations. **Scale handling (2026-08-01):** `freeze_scale` (default True) holds the robust scale at its FIRST-sweep estimate — re-estimating each sweep is the classic swamping feedback (trimmed scatter → tighter threshold → flags epochs that were never anomalous); `scale_floor_fraction` (default 0.02, relative to the MEDIAN LOCAL scale) guards the Pearson 2016 §3 MAD-implosion. The reference matters: against the GLOBAL scale the smallest legitimate local scale spans 0.0020–0.166 across the working set, because unrest inflates ŝ and quiet stretches look pathological — a global-referenced 0.05 suppressed 36 % of SENG's East epochs whose windows held entirely distinct values **Running window (2026-10-19, design §15):** `detect_outliers_running` — PRIOR-FREE (no model, steps, events or formal σ): each epoch vs two one-sided robust lines ±`running_half_window_days` (10 d; repeated-median start + bisquare — a distance kernel or LS start hands adjacent blunders the leverage), in units of the first-difference noise ±60 d; candidate only when it overshoots BOTH sides on one sign (between = transition), one-sided → protected/provisional, run rule on same-sign excursions > `max_run_days`. k = `running_n_sigma` (4.5). DEFAULT `OutlierParams.method="running"` since 2026-10-19 (BGÓ) — `"model"` selectable; `detect_outliers` ignores `method` (gps_api uses its `.fits`) — geo_dataread's view path dispatches, and since 2026-10-19 `estimate_detrend` too (tag `running_window_robust`). Reykjanes: model aborts 18/43 stations, running 0 |
| `shared_tau` | ✅ implemented (2026-10-28, gpsprod transient rate) | **One τ shared by many series** — `profile_shared_tau` (summed VARPRO profile over stations×components, no block design; σ_θ from the profile curvature = varpro's bordered σ, test-pinned; Δχ²=ŝ² interval, open edges warn) and `transient_rate` (τ fixed → linear WLS; dx/dt on any date = `rate + Φ/τ·e^(−Δt/τ)`, σ incl. (∂r/∂θ)²σ_θ² by refitting at θ±h). Svartsengi 2025–26: half-life ≈ 60 d, shared by 26 stations |
| `network` | ✅ implemented (2026-10-21) | **Network days** — whole-solution bad days: `day_scores` (a station's two-sided running votes, NaN = no verdict; needs `OutlierDetection.two_sided`) → `network_days` (share of voting stations with a > 6 σ two-sided blunder: ≥ 50 % decided, 30–50 % partial, ≥ 20 voters). 190-station scan bimodal (30 days ≥ 60 %, none 50–60 %); steps vote 0. Caller: geo_dataread `gps-network-days` |
| `preprocess` | ✅ implemented (refactor-B slice 2) | `screen_uncertainty` (formal-σ epoch screen), `prep_plot_series`/`prep_neu_series` — the two explicit legacy profiles (D1: plot/getData `iprep` vs .NEU/gamittoNEU `vshift`), bit-parity on live paths, geo_dataread goldens pin them end-to-end |
| `displacement` | ✅ implemented (2026-10-26, gpsprod step 1, `../PLAN-gpsprod.md`) | End levels across a period: `end_level` (inverse-variance mean in a `[start,end)` window), `level_sigma` = **max**(k_day·σ_apr, σ_apr·√χ²/ν, s_day/√n) — never a product (review B1), `end_displacement` (quadrature), `neighbour_check` (N ≤ 2 ends vs the line through adjacent days, 4σ), `line_value_at` (LineFit at an epoch: level σ × max(k_day, √χ²/ν), rate σ × k(T)), exact `displacement_from_rate`/`rate_from_displacement`; `step_displacement` (two lines evaluated at the event's edges, AFTER − BEFORE; step 2); `gls_mean` (3-D points with full covariances, centred for ECEF precision; step 4 coords). `rate_quality.LineFit` gained defaulted `level`/`sigma_level_apriori`/`t_mean` |
| `velocity` | ✅ implemented (WLS) | `estimate_velocity` (WLS + formal σ, `method="wls"`), `sliding_velocity`, magnitude/azimuth (+σ); `detectability_floor` stub |
| `transient` | ✅ ported (GBIS4TS), CI-parity green, **H3-optimized** | `bpd1/bpd2_forward`, `noise_covariance` (Williams 2003), `log_likelihood`, `run_inversion` (MCMC+annealing), `detect_breakpoints`. BPD1+BPD2 recover; **TS14 windowed parity matches MATLAB** (dv/tb; raw window — the leaf auto-conditions the ±5 mm-prior zero-reference contract, `y_ref` provenance). **H3 (2026-07-11):** hot loop uses exact O(N²) generalized-Schur likelihood (`_schur_logdet_quad`; C is NOT Toeplitz — Hosking 1981); 27.9× @ N=1825 (248.8→8.9 ms/sample; 1e6-run chain 2.9 d→2.5 h); parity ≤4e-12 in lnP; C/Rust settled: stay NumPy (PLAN-analysis-lane §3). **Full-fidelity `test_ts14_full_reference` PASSED 2026-07-11** (125 s on the Schur path; posterior optimum + 95% intervals inside SI Table S4 for v/dv/tb/κ/amp). Vendored MATLAB + map: `reference/gbis4ts/` |
| `empirical_sigma` | ✅ implemented (2026-10-09) | **Realistic DAILY σ** (not rate σ — that is `noise`): `consecutive_differences`/`daily_scatter` (robust MAD of one-step differences ÷√2 — trend/step/seasonal-proof, von Neumann 1941), `sigma_scale_factor` (k = MAD of Δy/√(σᵢ²+σᵢ₊₁²)), `shared_fraction` (ρ = 1 − s_AB²/(s_A²+s_B²)), `CommonModeModel` + `shared_fraction_model`/`fit_common_mode` (ρ(d) = ρ∞ + (ρ₀−ρ∞)e^(−d/L), soft-L1), `baseline_sigma` (√(σ_A²+σ_B²−2ρσ_Aσ_B)). Why: formal GLOBK baseline σ is flat with length while the scatter is not; IMO TOT 2023–26 fit ρ₀≈0.92–0.96, ρ∞≈0.5, L≈6/27/10 km (N/E/U). **Out-of-sample (fit 2023–24 on half the pairs, test 2025–26 on the rest): NRMS 0.52/0.51/0.33 (TOT quadrature) → 0.91/0.91/0.94**, flat with distance (slightly optimistic < 1 km). Validation script: `~/gps-data/curation/sinex/validate_empirical_sigma.py` |
| `deformation` | ✅ implemented (GPS-only) | Mogi/McTigue/Okada forwards + NLLS inversions (`mogi_invert`, `okada_invert`), Bayesian `mogi_invert_bayes` (shared `_mcmc` sampler), **distributed slip** (`discretize_fault` → `okada_greens` → `okada_invert_slip`: Laplacian-regularized ± non-negative linear inversion, `slip_lcurve`/`lcurve_corner` λ selection — Okada 1985; Harris & Segall 1987; Jónsson et al. 2002; Aster et al. 2018 ch. 4), ΔV↔ΔP/rate products. Joint GPS+InSAR → `joint` |
| `joint` | ✅ implemented (2026-07-12) | **Joint GPS+InSAR Mogi inversion** — `los_unit_vector`/`los_project` (ground→satellite ENU unit vector; **positive LOS = motion toward satellite/range decrease** — Hanssen 2001 ch. 2, Fialko et al. 2001 eq. 1), `InsarLos` leaf contract (downsampled points + σ or dense cov; quadtree/variogram = reader's job, Lohman & Simons 2005), per-track offset/linear-ramp nuisance (`ramp_design`, Bagnardi & Hooper 2018), `mogi_invert_joint` (whitened NLLS, analytic LOS-projected Jacobian) with **Helmert VCE** dataset weighting (`variance_components` — Sudhaus & Jónsson 2009; Koch 1999 ch. 3). **Depth–ΔV trade-off break test-pinned** (`test_joint.py` exit gate): 5-station synthetic — empirical σ_depth 986→252 m (×0.26) single descending track; formal σ_depth 523→215 m, cov(d,ΔV) ×0.14, ρ 0.972→0.917; asc+desc (Wright et al. 2004) tightens further (σ_depth 171 m). Bayesian joint variant on `_mcmc` = next slice; real InSAR via KITE reader (geo_dataread) = later |

> **Analysis-lane re-scope (2026-07-10, [`../PLAN-analysis-lane.md`](../PLAN-analysis-lane.md)):**
> `transient` (GBIS4TS) is **un-backburnered and ported** (H1). `velocity` ships **WLS**;
> the colored-noise/honest-σ upgrade is GBIS itself (`method="gbis"`, later slice).
> Base functions H4 + velocity H5 landed 2026-07-10. **Only `deformation` stays parked.**
> H1's full-fidelity `Verification/TS14` numerical parity gate **PASSED 2026-07-11**
> (`GPS_ANALYSIS_RUN_VERIFICATION=1`, now 125 s via H3's Schur path) — port confirmed
> vs SI Table S4. **Zero-reference input contract (Option B, 2026-07-11):** the leaf
> auto-conditions — `run_inversion`/`detect_breakpoints` fit `y − median(y[:30])`
> (`baseline_epochs`, 0 disables) against the fixed ±5 mm intercept prior and report
> intercepts back in the input frame (`InversionResult.y_ref`, the `velocity.t_ref`
> precedent); a saturation guard raises `ValueError` instead of returning a fit whose
> offset leaked into the trend. Shift-invariance + guard are test-pinned.
> **Seasonal-aware variant (#2, 2026-07-11):** new model codes `BPD1S`/`BPD2S`
> (`detect_breakpoints(..., seasonal=True)`, `run_inversion(model="BPD1S")`,
> `bpd1_seasonal_forward`) add annual+semiannual cos/sin terms (Blewitt & Lavallée 2002,
> mirrors `models.periodic`) between the trajectory and noise blocks and **co-estimate**
> them with break/rate/noise (joint, not pre-removal). Seasonal-blind BPD1/BPD2 stay
> byte-identical (TS14 optimum unchanged); H3 Schur likelihood + #1 conditioning inherited
> (seasonal intercept prior widened ±5→±(5+2√2·A_max)≈47 mm, sized so the guard
> never false-fires on legitimate high-amplitude vertical seasonal, since the median baseline
> carries the seasonal window-mean). Debiasing test-pinned: on a break+seasonal+colored-noise synthetic
> the blind rate-change error is ~57× the seasonal-aware one and the break is misplaced ~0.4 yr.

## Commands

```bash
uv sync --all-groups
uv run ruff check src tests && uv run black --check src tests
uv run mypy src tests && uv run pytest
```

- Python ≥3.13, hatchling, uv; ruff+black+mypy(strict) zero warnings.
- Home: **GitHub** (libs); CI: `.github/workflows/ci.yml`.

---
*Last reviewed: 2026-11-12 (inverse_velocity: trial module on feat/inverse-velocity). 2026-11-10 (rtk_alarm: window offset + alarm level, RTK trigger T1). 2026-10-30 (direction: motion_direction). 2026-10-28 (shared_tau module, gpsprod transient rate); 2026-10-26 (displacement module, gpsprod step 1); 2026-10-19 (outliers: prior-free running window, design §15); 2026-10-14 (detrend `groups=` / `select_record_groups`); 2026-09-13 (package-wide parallel code review — `docs/REVIEW_2026-09-13_package.md`:
~42 findings across all 16 modules, the load-bearing ones reproduced with numbers. The four branch
blockers in `staged` are FIXED here (apply-path guard, HeldFromStage ownership, record_group_mask
contract, evaluate_group_values curvature; 11 new tests, 9 fail against the pre-fix source).
Outstanding and prioritized in that document: the borrowed-secular datum leak (leaf + gps_api
precompute), near-vertical Okada kernels, VARPRO amplitude covariance, `freeze_scale` not freezing
the global identifier, the BPD2 inflate→deflate chain freeze, and the median-of-30 transient
baseline. Verified clean and not worth re-checking: the LOS sign convention, the analytic joint
Jacobian, χ²/dof consistency, classifier totality, the leaf guard, and `preprocess` parity.)
Previous 2026-08-26 (staged: apply-only stages — `Stage(free=())` +
holds applies the composed held values without fitting, `held_covariance
= "applied"`, covariance all-zero (no invented uncertainty); the all-borrowed
station of design §2.6 was unrepresentable before. New `evaluate_group_values`:
name-driven secular/periodic evaluation on the Term classes, powering
geo_dataread's cross-station borrow re-anchoring. Previous 2026-08-01: NEW `staged` module — held-partition fitting with the
PROPAGATED two-stage covariance `C_cond + K·C_v·Kᵀ` (cross term identically zero on
nested windows, so Murphy–Topel is unnecessary; verified 1.2e-11) and `estimate_staged`,
which turns katlafitlong into a two-line plan and implements §2.6 borrowing as the same
mechanism. Also: `estimate_detrend(segments=)` union fit domains with per-segment
`max_gap_years` and summed-coverage `min_span_years`; `baseline.slice_windows`;
`with_steps` now nests; design-width validation; `velocity` resolves DERIVED designs
(it silently dropped step-augmented models to curve_fit); `RECORD_VERSION` split into
emit vs `SUPPORTED_RECORD_VERSIONS`; `outliers` freezes the robust scale across sweeps
and floors the local scale against MAD implosion. Established-algorithm audit vs HECTOR
(GPL-3, source read): ours is measurably better for curation — global IQR on OLS
residuals vs robust Huber + windowed Hampel + signal protection; isolated-spike TP at
6/8/10 mm 0.11/0.42/0.73 vs 0.25/0.56/0.79 — and Bos et al. 2013 is already cited
throughout `noise`. HECTOR's `findoffset` BIC_c is queued as a later phase; DOGEx
(Gazeaux 2013) is the benchmark any detector gets scored on. Previous 2026-07-14: stored-parameter detrending leaf per
`docs/DESIGN_live_detrending.md` §0 locked decisions: `estimate_detrend` (gates → steps →
`detect_outliers` → clean WLS, method tag + frame passthrough), record serialization
(`TrajectoryParams.to_record`/`from_record` + self-contained station records with borrowed
provenance), pure apply-by-record at any epoch, `select_terms`. Previous 2026-07-13: `outliers` module — model-aware outlier detection with signal protection per `docs/DESIGN_outlier_detection.md`: Hampel + global identifiers on studentized residuals of a Huber step-augmented trajectory fit, PROTECT_* bitmask protection stage, candidate-fraction abort, SuspectedEvent hints; `models.heaviside_steps` + `fitting.with_steps` added, `reject_outliers` demoted to exploratory. Previous 2026-07-12: `joint` module — joint GPS+InSAR Mogi inversion, Helmert-VCE weighting, depth–ΔV trade-off break test-pinned; shared `_mcmc` core; Okada distributed slip.)*
