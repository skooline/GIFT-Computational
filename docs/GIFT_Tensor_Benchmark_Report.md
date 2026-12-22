# GIFT Tensor-Source Predictive Benchmark v2
**Computational research report | 22 December 2026 | synthetic controls only**

## 1. Objective and main conclusion

ปรับจาก benchmark v1 เพื่อแทน scalar reinforcement proxy ด้วย covariance contrast จาก Gibbs choice (Paper II) และแทน scalar belief potential proxy ด้วย information tensor จาก report-induced belief measure (Paper V) พร้อมแยกช่วงได้รับข่าวลือจากช่วงได้รับ reward feedback.

**ผลหลัก:** ภายใต้ dual-geometry generator Evolving Metric ได้ Log Loss ต่ำกว่า Bayesian Learning และ RL ในทุก seed ที่ทดสอบ แต่ความได้เปรียบเหนือ matched Fixed Metric, Utility + Tensor History และ Utility × Target (linear) มีขนาดต่ำกว่า 0.005 nats/trial ตามเกณฑ์ที่ใช้ใน benchmark เดิม ไม่พบหลักฐานสนับสนุน meaningful incremental geometric advantage ภายใต้การตั้งค่าจำลองนี้ แม้ geometry generator ใช้กลไกของ GIFT เองก็ตาม. ผลนี้ไม่ใช่หลักฐานว่า GIFT ผิดโดยทั่วไป และไม่ใช่ผลการทดลองกับมนุษย์.

## 2. Mathematical specification

The reference field law (Pinmook, GIFT Paper V, Eq. 6) is

$$
\partial_t g-\mathcal L_V g+2D_* \operatorname{Ric}
=\kappa T^{(R)}+\lambda Q,\quad \lambda=2D_*(1-\eta).
$$

### 2.1 Reinforcement tensor (Paper II, Eq. 1–2)

At fixed interaction coordinates, define $U_R=U_0+r$, with Gibbs law $p_s(j|x)\propto \exp(\beta U_s(x,j))$ and $\beta=1$. The common interaction map is the identity. With $v_s(j)=d_x U_s(j)$,

$$
C_s=\mathbb E_{p_s}[(v_s-\mathbb E v_s)\otimes(v_s-\mathbb E v_s)],\quad
T^{(R)}=C_R-C_0 .
$$

For two alternatives use the exact identity $C_s=p_s(1-p_s)\,d\Delta U_s\otimes d\Delta U_s$, where $\Delta U_s=U_s(1)-U_s(0)$ and $p_s$ means the probability of alternative 1. On $[-1,1]^2$ let

$$
\Delta U_0=B_t+V_t+1.15(d_0\cos\pi x-d_1\cos\pi y),
$$

$$
\Delta r=(2Y_t-1)\,1.15(R_t-q_{Y_t,t})(1+\cos(\pi x_{Y_t})),\quad x_0=x,\ x_1=y.
$$

Here $B_t$ is belief contrast and $V_t$ RL value contrast before choice, $R_t$ reward, $q_{Y_t,t}$ selected-action value before feedback. The code computes all three covariant components $T_{xx},T_{xy},T_{yy}$ on an 8×8 quadrature grid and projects $\operatorname{tr}_I(T)/4$ onto four modes. This is a chosen smooth reward-to-utility intervention, not a fitted universal psychological law. The auxiliary source utility is fixed ahead of fitting and distinct from the fitted observation logit. Prediction error modulates the intervention; it is NOT identified with $T^{(R)}$. With zero intervention the covariance contrast is zero.

### 2.2 Rumor and information tensor (Paper V, Proposition 6.2)

A latent better option switches with probability 0.03 per trial. Reports arrive with probability 0.65. Objective reliability is randomly 0.80 or 0.55; credibility randomly 0.65 or 1.35 independently of reliability. A report can be incorrect; it is received once or three times as the *same* rumor, with a prescribed delay 0, 1, or 3 before the ensuing choice. No outcome feedback is received during that delay. Chosen-action reward probability is 0.75 when the choice matches the latent option and 0.25 otherwise. Report truth is available only as synthetic audit metadata, never a model feature.

Spatial belief measure $dm\propto e^{H}dxdy$, $H=h_x\cos\pi x+h_y\cos\pi y$, is updated at a report event:

$$
dm^+=\frac{e^\phi dm^-}{Z},\quad \phi=0.12 E_t\cos(\pi x_{\rm axis}),\quad
E_t=\omega c n(2M_t-1)\log\frac{\rho}{1-\rho}.
$$

Here $\omega$ is the candidate calibration, $c$ credibility, $n$ number of copies, $\rho$ objective reliability, and $M$ the reported choice. If absent, $E_t=0$. The state $h$ decays by factor 0.48 before each event (explicit forgetting assumption). The normative deduplication candidate uses one copy and ignores subjective credibility. Other candidates use power likelihood; repeated copies intentionally model perceived independent evidence, not normative independence.

At a common flat reference metric $I$, $f=-H+\mathrm{const}$ and

$$
Q[f]=df\otimes df+(\Delta_0f-|\nabla_0f|^2)I .
$$

All covariant components can be computed explicitly. At fixed metric, the report jump $J=Q[f-\phi]-Q[f]$ satisfies

$$
J=-df\otimes d\phi-d\phi\otimes df+d\phi\otimes d\phi
+(-\Delta_0\phi+2\langle df,d\phi\rangle-|\nabla_0\phi|^2)I.
$$

The code checks this identity numerically. It computes the exact flat-reference trace projection analytically using the four Fourier modes $(\cos\pi x,\cos\pi y,\cos2\pi x,\cos2\pi y)$:

$$
P_Q(h)=\pi^2(h_x/2,h_y/2,h_x^2/8,h_y^2/8).
$$

Thus $J$ contains nonlinear evidence terms and does not depend on verified truth at fixed evidence potential. The program generates rumors exogenously; $Q$ describes their geometric consequence, not creation/spread or detection of falsehood itself. At reception, $m$ changes but $g$ does not jump.

### 2.3 Reduced field response and geometry-dependent observation model

Let $\psi$ be the four modes and $k^2=(1,1,4,4)$. Use conformal $g=e^{2a\cdot\psi}I$. Exact flat-reference source projections are $P_R=\operatorname{proj}(\operatorname{tr}_I T^{(R)}/4)$ and $P_Q$ above. A linear projected field response with fixed effective damping uses the equilibrium mode vectors

$$
e_R=3.2\,P_R/(\pi^2 k^2),\qquad e_Q=0.55\,P_Q/(\pi^2 k^2)
$$

(componentwise division). For duration $\tau$ and source $e$, the update is $A^+=0.78^{\tau k^2}A^-+(1-0.78^{\tau k^2})e$. Before choice only the updated information source acts and the previous reinforcement contribution decays during the report-to-choice delay; after the chosen reward both channels evolve during one unit interval. Each channel has memory. Combine $a=s_R A_R+s_Q A_Q$, each scale in {-1,0,1} independently selected on validation. A fixed L1 cap of 0.40 bounds the near-flat amplitude. In the main dual-geometry run the cap is never reached on test participants. Therefore $g$ is positive definite and

$$
K=\pi^2 e^{-2a\cdot\psi}\sum_j k_j^2a_j\psi_j .
$$

The program calculates squared *axis-path* costs by 10-point Gauss–Legendre quadrature of conformal path lengths from the origin to each target. It does not solve for a global length-minimizing geodesic. Observation logit is $w_0+w_P P_t+w_B B_t+w_V V_t+w_C (L_0^2-L_1^2)$. The fixed metric uses two predefined static mode templates, evolving metric uses the two source responses, and matched controls use the same source histories with a fixed reference target (history only) or first-order target interaction. The linear control is a genuine ordinary utility parameterization of the first-order geometric interaction.

**Scope:** This is not the full tensor PDE; trace-free modes, full metric dependence of $Q(g,m)$, nonlinear Ricci coupling, transport, and other spatial modes are omitted. $\lambda$ and $\kappa$ are not separately inferred physical constants; the equilibrium-scale/damping parameterization is a flat-background Galerkin closure. Stronger coupling might change results; do not retune it to force GIFT to win.

## 3. Fair evaluation protocol

- Six controlled generators: Bayesian, RL, nongeometric history, reinforcement-only geometry, rumor-only geometry, dual geometry. The geometry-positive generators share the reduced mechanism, so performance is conditional mechanism recovery, not empirical validation.
- 180 simulated participants × 150 trials × 6 regimes = 162,000 observations per seed; three fresh final seeds 20261225–27 = 486,000 simulated observations. A development run using seed 20261222 preceded the final three runs; we expanded the report-policy grid to include normative deduplication without increasing source strength. The final primary run was repeated after adding audit-only truth labels; all main metrics, paired gains, configs and tensor diagnostics are byte-identical.
- Same complete sequences and participant partitions for every comparator. 108 training, 36 validation, 36 held-out participants; first 105 trials fit/select and refit on train+validation. Test: 5,400 trials per regime from unseen participants; chronological: 6,480 later trials (144 × 45).
- All models receive same current report, targets and prior choices/outcomes. Parameters frozen on test; causal prequential one-step prediction uses feedback only after scoring. Not autonomous trajectory rollout.
- Four requested core models: Bayesian, RL, GIFT Fixed, GIFT Evolving; two matched utility controls and two source ablations. All matched variants have 5 logistic coefficients + 4 grid-selected hyperparameters and 108 candidate fits; each baseline has 4 coefficients + 2 hyperparameters and 6 distinct candidates; ablations have 5 coefficients + 3 hyperparameters and 36 candidates. Ridge penalty .001 everywhere. Grid: hazard .03/.08, report policy normative deduplication or calibration .75/1, RL rate .20/.40; source scales as above. Simpler models are not padded. Parameter matching does not guarantee equal flexibility; static templates and auxiliary tensor utility are model assumptions.
- Lower is better: natural-log loss, binary Brier. Higher is better: switch accuracy and balanced switch accuracy. Switch = change from observed preceding binary choice; first trial excluded; switch accuracy is largely recoded choice accuracy; balanced score mitigates majority stay.
- Participant-cluster paired bootstrap, 3,000 draws, threshold 0.005 nats/trial (the illustrative practical threshold retained from v1). Lower bound above threshold supports meaningful gain; upper bound below threshold does not support it; crossing threshold is inconclusive. Conditional on fitted models, exploratory unadjusted intervals, no re-estimation uncertainty.


## 4. Numerical results (seed 20261225)

### 4.1 Primary log loss across all regimes, core + matched controls

| Regime | Bayesian | RL | Fixed | Evolving | History | Linear utility |
| --- | --- | --- | --- | --- | --- | --- |
| Bayesian control | 0.363700 | 0.398991 | **0.362878** | 0.363810 | 0.363905 | 0.363809 |
| RL control | 0.459514 | 0.437182 | **0.436511** | 0.438030 | 0.437884 | 0.438038 |
| History control | 0.362733 | 0.379790 | **0.355693** | 0.356838 | 0.356215 | 0.356836 |
| Reinforcement geometry | 0.354769 | 0.379681 | **0.351276** | 0.352339 | 0.352466 | 0.352341 |
| Rumor geometry | 0.374036 | 0.390022 | 0.371184 | **0.369439** | 0.370898 | 0.369540 |
| Dual geometry | 0.367489 | 0.383991 | 0.362889 | **0.361887** | 0.362534 | 0.361916 |

In the main seed, fixed dominates the Bayesian, RL, nongeometric history and reinforcement-only geometry regimes on log loss. Evolving leads the four core models in rumor/dual geometry but by small margins. This is a more demanding and different synthetic design than v1, not a direct comparison of v1 and v2 effect sizes.

### 4.2 Dual-geometry unseen-participant scores

| Model | Log loss | Brier | Switch accuracy | Balanced switch accuracy |
| --- | --- | --- | --- | --- |
| Bayesian Learning | 0.367489 | 0.111550 | 85.27% | 75.48% |
| Reinforcement Learning | 0.383991 | 0.117231 | 84.60% | 72.82% |
| GIFT Fixed Metric | 0.362889 | 0.109883 | 85.61% | 76.23% |
| GIFT Evolving Metric | 0.361887 | 0.109707 | 85.61% | 76.08% |
| Utility + Tensor History | 0.362534 | 0.109889 | 85.48% | 75.87% |
| Utility x Target (linear) | 0.361916 | 0.109708 | 85.61% | 76.08% |
| GIFT Reinforcement Only | 0.363661 | 0.110181 | 85.59% | 76.14% |
| GIFT Information Only | 0.361889 | 0.109741 | 85.51% | 75.94% |

The stay-only classifier would score about 75.04% given 24.96% switch prevalence. Evolving and Fixed have identical raw switch accuracy (85.61%); Fixed is slightly higher on balanced switch accuracy. This prevents a claim that evolving geometry clearly improves prediction of actual behavioral switching.

### 4.3 Paired gains, dual geometry

| Comparator | Gain vs evolving | 95% CI | Decision |
| --- | --- | --- | --- |
| Bayesian Learning | 0.005603 | [0.003514, 0.007779] | inconclusive |
| Reinforcement Learning | 0.022105 | [0.017635, 0.026474] | supports meaningful gain |
| GIFT Fixed Metric | 0.001002 | [-0.000300, 0.002349] | meaningful gain not supported |
| Utility + Tensor History | 0.000648 | [-0.000110, 0.001396] | meaningful gain not supported |
| Utility x Target (linear) | 0.000030 | [-0.000075, 0.000130] | meaningful gain not supported |
| GIFT Reinforcement Only | 0.001774 | [0.000477, 0.003097] | meaningful gain not supported |
| GIFT Information Only | 0.000003 | [-0.000302, 0.000319] | meaningful gain not supported |

Positive gain favors evolving. Bayesian gain crosses the 0.005 practical threshold interval; benefit vs RL is larger but this is NOT evidence of an independent geometry contribution, since even fixed GIFT combines belief and RL. Against all three matched controls, the upper confidence bound is below 0.005.

### 4.4 Three-seed replication, dual geometry, unseen participants

| Seed | Comparator | Gain | 95% CI |
| --- | --- | --- | --- |
| 20261225 | GIFT Fixed Metric | 0.001002 | [-0.000300, 0.002349] |
| 20261225 | Utility + Tensor History | 0.000648 | [-0.000110, 0.001396] |
| 20261225 | Utility x Target (linear) | 0.000030 | [-0.000075, 0.000130] |
| 20261225 | GIFT Reinforcement Only | 0.001774 | [0.000477, 0.003097] |
| 20261225 | GIFT Information Only | 0.000003 | [-0.000302, 0.000319] |
| 20261226 | GIFT Fixed Metric | 0.001028 | [-0.000598, 0.002743] |
| 20261226 | Utility + Tensor History | 0.000836 | [-0.000088, 0.001687] |
| 20261226 | Utility x Target (linear) | 0.000097 | [-0.000004, 0.000228] |
| 20261226 | GIFT Reinforcement Only | 0.002194 | [0.000894, 0.003491] |
| 20261226 | GIFT Information Only | -0.000251 | [-0.000481, -0.000002] |
| 20261227 | GIFT Fixed Metric | 0.001505 | [0.000442, 0.002684] |
| 20261227 | Utility + Tensor History | 0.001437 | [0.000576, 0.002296] |
| 20261227 | Utility x Target (linear) | 0.000110 | [0.000008, 0.000217] |
| 20261227 | GIFT Reinforcement Only | 0.002242 | [0.001222, 0.003352] |
| 20261227 | GIFT Information Only | 0.000250 | [-0.000102, 0.000587] |

Across all 6 regimes × 3 seeds × 3 matched comparisons, the maximum upper bound for participant-held-out gain is 0.003243 nats/trial (below 0.005). For the three Dual chronological comparisons against fixed, gains are 0.000611, 0.000795, 0.000277; all upper bounds below the threshold. The same broad conclusion is not dependent on a single seed.

## 5. What did the two sources contribute?

Main dual run selected both scales +1. Mean selected source-response mode norms: reinforcement 0.006723, information 0.042569; mean absolute grid curvature 0.332614, max absolute grid curvature 4.265674, observed lower metric eigenvalue bound 0.591752. No test amplitude cap activation (0.00%). These norms are dimensionless under chosen coupling constants, not universal measurements of human influence. Information Only approximates dual Evolving almost exactly; dropping Information (Reinforcement Only) makes log loss worse in all three unseen-participant Dual runs, but gains are below threshold. Dropping reinforcement does not yield consistent practical gain.

### Descriptive rumor subgroups, dual geometry (unseen participants)

| Model | Subgroup | Trials | Log loss | Switch accuracy |
| --- | --- | --- | --- | --- |
| GIFT Fixed Metric | all | 5400 | 0.362889 | 85.61% |
| GIFT Fixed Metric | report lag 0 | 1162 | 0.367791 | 84.90% |
| GIFT Fixed Metric | report lag 3 | 1212 | 0.356703 | 85.92% |
| GIFT Fixed Metric | repeated rumor | 1808 | 0.359197 | 85.83% |
| GIFT Fixed Metric | no report | 1897 | 0.363451 | 85.71% |
| GIFT Fixed Metric | accurate report (audit only) | 2383 | 0.332486 | 87.57% |
| GIFT Fixed Metric | false report (audit only) | 1120 | 0.426622 | 81.24% |
| GIFT Evolving Metric | all | 5400 | 0.361887 | 85.61% |
| GIFT Evolving Metric | report lag 0 | 1162 | 0.365621 | 85.07% |
| GIFT Evolving Metric | report lag 3 | 1212 | 0.352820 | 85.83% |
| GIFT Evolving Metric | repeated rumor | 1808 | 0.357258 | 85.55% |
| GIFT Evolving Metric | no report | 1897 | 0.363714 | 85.87% |
| GIFT Evolving Metric | accurate report (audit only) | 2383 | 0.330721 | 87.40% |
| GIFT Evolving Metric | false report (audit only) | 1120 | 0.425102 | 81.33% |

Truth audit contains 2,383 accurate and 1,120 false reports on the held-out dual trials (among 3,503 reports). False-report prediction is more difficult here. This comparison is descriptive; report truth is correlated with task reward and state, and is entirely excluded from all model features. Paper V truth-blindness means equal evidence potential at the same prior/metric gives equal tensor jump; it does not claim equal unconditional behavioral prediction performance on true and false reports.

## 6. Identifiability and scientific conclusion

An unrestricted probability/utility model with effective utility $\widetilde U_j(t)=U_j(t)-\alpha L_{g_t}(x,y_j)^2$ reproduces the exact GIFT choice probabilities. The closely performing linear history × target control highlights the issue empirically in this reduced benchmark. No general logical distinction from arbitrary utility/probability is established by choice data alone. A geometric framework can remain valuable for compact restrictions, transfer tasks, independent metric measurements and falsifiable predictions, but not for an inherent predictive advantage by definition.

**Recommended next work:** use actual experimental observations; randomize report reliability, duplicate receipt, direction/target positions, feedback timing and delay independently, elicit belief, and measure target distances independently of choice data. Calibrate likelihood, source coupling and utility mapping before testing; compare hierarchical/contextual Bayes and RL, flexible history-target utilities, fixed and evolving metrics, source ablations. Consider the fully coupled field PDE only with numerical convergence and stability checks. No human evidence exists in these numerical runs.

## 7. Verification / reproducibility

Self-tests passed: analytic Q projection vs spatial quadrature, Paper V J identity, Gibbs covariance and zero reinforcement, zero-delay event continuity, no leakage of current/future action/reward, matched null amplitudes, first-order path-cost derivative and rumor deduplication. Verified all 96 primary metric rows directly from held-out prediction archive; observations identical across models; held-out subjects disjoint from chronological group; first chronological test at trial index 105. The final audit-only addition left all primary metric/paired/config/diagnostic bytes unchanged and observed synthetic input columns exactly identical. Changing truth-audit labels has no effect on state features. Table values are generated directly from the results CSVs.
