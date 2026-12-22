# GIFT tensor-source benchmark (v2)

**Synthetic controls — not human evidence.** This revision implements covariance-contrast reinforcement and report-induced information sources rather than the original scalar prediction-error approximation. The previous code and the published v1 numerical results remain available separately.

## Run/reproduce

Python 3.10+; install the repository's requirements. Versions used: NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, matplotlib 3.10.8.

```bash
python -m pip install -r requirements-lock.txt
python gift_benchmark.py --self-test-only
python gift_benchmark.py --seed 20261225 --out runs/tensor_20261225 --save-predictions
python gift_benchmark.py --seed 20261226 --out runs/tensor_20261226
python gift_benchmark.py --seed 20261227 --out runs/tensor_20261227
```

All three final seeds use 180 simulated participants × 150 trials × 6 regimes. Default comparisons include the 4 requested core models, 2 equally parameterized nongeometric controls, and 2 source ablations. The full program now optionally exports truth-match labels as *audit data only*, not inputs to any predictor. The primary seed was rerun after adding audit-only labels; replicate primary metrics are from the same fitting implementation before the audit-only output change.

A development pilot with seed 20261222 used the power-update policies only. Before the final runs, the report policy grid was expanded to include a normative deduplication policy (treat copies of one rumor as one evidence item and use the objective likelihood). All final seeds are different; the source strengths were not increased to force a larger gain.

### External task-compatible CSV

```bash
python gift_benchmark.py --csv my_task.csv --out human_results --save-predictions
```

The data must be complete balanced panels, at least 15 participants and 20 trials; use many more for inference. Optional dataset name separates cohorts. All distances and credibility/reliability should be measured or specified by design independently of evaluated choices. External data must use the same binary switching-latent-state task and feedback likelihood assumptions or the observation model must be revised.

| Column | Meaning |
|---|---|
| participant, trial | participant ID, unique ordered trial |
| report | -1 absent, 0/1 favors option |
| reliability | known objective likelihood P(report agrees with latent state), in (0.5, 1) |
| credibility | assigned subjective credibility, in [0,1.35] |
| copies | 0 when absent; 1–3 receptions of same report |
| axis | spatial evidence profile mode, 0/1 |
| lag | report-to-decision delay 0, 1 or 3 |
| choice | observed 0/1 action |
| reward | chosen-action binary outcome, observed after prediction; task assumes .75 favorable/.25 unfavorable |
| distance0, distance1 | independently specified target distances, in (0,1] |
| audit_report_truth | optional post-hoc label -1 absent, 0 false, 1 accurate; never used in model states, features, train or validation |
| dataset | optional dataset/regime label |

### Outputs

- metrics.csv: both held-out splits, log loss, Brier, switch accuracy, balanced switch accuracy, complexity.
- paired_gains.csv: paired participant-cluster bootstrap gain versus evolving metric, 95% percentile bounds.
- tensor_diagnostics.csv: selected scales, projected source norms, metric modes, curvature on quadrature grid, safety cap rate and lower eigenvalue bound.
- report_subgroups.csv: performance for no report, lag 0 and 3, repeated rumor; optional truth-audit groups (descriptive, not randomized causal contrasts).
- model_configs.json / protocol.json: selected hyperparameters and reproducibility settings.
- benchmark.png: figure.
- synthetic_trials.csv.gz and optional heldout_predictions.csv.gz: raw generated data and exact scored predictions. Large archives are generated locally, not checked into GitHub.
- replication_*.csv in the repository: all three final independent simulation seeds' summary metrics/gains/diagnostics.

### Mathematical scope

See the v2 report for equations and assumptions. The four-mode conformal response uses actual binary Gibbs covariance contrast, exact flat-background information tensor, Galerkin trace projection and preset damping, not a fully coupled Ricci-flow solver. Q measures the response to evidence, not report truth. The metric mode evolves during known report-to-choice delays and after reward feedback; no instantaneous metric jump is imposed. Choice uses a quadrature approximation to squared conformal axis-path length, not a guaranteed globally minimizing geodesic. The utility-history controls share the same latent signals and candidate count. In particular the linear target interaction is a first-order nongeometric approximation of the same geometric cost, and an unrestricted effective utility is observationally equivalent.

**Primary result:** see archived paired intervals; an improvement over a simpler Bayesian/RL baseline alone does not establish a geometric advantage. The preselected illustrative threshold is 0.005 nats/trial, and the paired intervals condition on fitted models.

### Manuscript

The English-language v2 manuscript is available as [GIFT_Tensor_Source_Validation.tex](../paper/GIFT_Tensor_Source_Validation.tex). Compile from the repository root or paper directory with pdfLaTeX (two passes) and keep the archived v2 figure in its documented path. The source was compiled successfully during preparation.
