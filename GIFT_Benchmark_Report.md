# Behavioral GIFT — Held-out Predictive Validation (Synthetic Controls)

**รายงานการทดลองเชิงคำนวณ | 22 ธันวาคม 2569**

## ข้อสรุปสำคัญและขอบเขต

งานนี้ทดสอบว่ากระบวนการคำนวณสามารถตรวจจับประโยชน์ของ evolving metric ได้หรือไม่เมื่อข้อมูลมีกลไกดังกล่าว และไม่ควรให้คะแนนสูงอย่างไม่เป็นธรรมเมื่อข้อมูลมาจากกลไกอื่น ข้อมูลทั้งหมดในการรันที่รายงานเป็น **ข้อมูลจำลอง ไม่ใช่ข้อมูลมนุษย์จริง** การทดลองนี้จึงเป็นการตรวจสอบ pipeline และ parameter/mechanism recovery ภายใต้สมมติฐานของโปรแกรม ไม่ใช่ข้อพิสูจน์ว่า GIFT ทำนายพฤติกรรมมนุษย์ได้ดีกว่าทฤษฎีอื่น

## 1. Model specification

เปรียบเทียบแบบจำลองหลักสี่แบบและตัวควบคุมเสริมหนึ่งแบบ:

1. Bayesian Learning: hazard prior, อัปเดตด้วยรายงานและ feedback ตาม likelihood ที่กำหนดโดยการทดลอง
2. Reinforcement Learning: cue-to-value update จากรายงาน ตามด้วย delta-rule เรียนรู้จาก reward prediction error ของทางเลือกที่เลือก
3. GIFT Fixed Metric: belief + RL + cost ของ metric ที่คงที่ (อาจโค้งได้)
4. GIFT Evolving Metric: belief + RL + cost ของ metric ที่เปลี่ยนตามประวัติ
5. Utility + History control: belief + RL + หน่วยความจำแบบเดียวกับข้อ 4 แต่เพิ่มใน utility แบบไม่ขึ้นกับระยะ/ทิศทางของ target

ให้ $B_t=2b_t-1$ เป็น Bayesian belief contrast; $R_t=q_{1,t}-q_{0,t}$ เป็น RL value contrast; $P_t$ เป็น previous-choice signed indicator. แบบจำลอง 3–5 ใช้ logit เดียวกัน:

$$
\operatorname{logit}p_t=w_0+w_P P_t+w_B B_t+w_R R_t+w_C C_t.
$$

$C_t$ คือ negative cost difference, เปลี่ยนเฉพาะรูปแบบในแต่ละ model. Bayesian และ RL ใช้เพียง belief หรือ RL term ตามลำดับ และใช้ flat distance difference. ทุกแบบจำลองยังคงใช้ probability law แบบ logistic/2-choice Softmax.

## 2. Relation to GIFT Paper V

อ้างอิงกรอบสมการของ Chewin Pinmook, *The Variational Origin of an Information Tensor: Unequal Perelman Weights, Curvature Response, and Linear Stability*, Paper V, Eq. (6), Section 6.4:

$$
\partial_t g-\mathcal{L}_Vg=-2D_*\mathrm{Ric}+\lambda Q+\kappa T^{(R)},\qquad
\lambda=2D_*(1-\eta).
$$

ในการทดลองนี้กำหนด $V=0$ และเลือก reduced conformal ansatz บน square patch:

$$
g=e^{2a(t)\psi(x,y)}I,\qquad \psi(x,y)=\cos(\pi x)-\cos(\pi y),\qquad \Delta\psi=-\pi^2\psi.
$$

ในสองมิติ $\mathrm{Ric}=-\Delta u\,I$, $K=-e^{-2u}\Delta u$, โดย $u=a\psi$. ดังนั้น

$$
K(x,y,t)=\pi^2a(t)e^{-2a(t)\psi}\psi(x,y).
$$

ความโค้งจริงไม่เป็นศูนย์ทั่วไปเมื่อ $a\ne0$. ตั้ง belief measure $dm\propto e^{h(t)\psi}dxdy$ และ $f=-\log(dm/dV_g)=2u-h\psi+\mathrm{const}$. ใช้ trace projection ของ Paper V information tensor $Q=df\otimes df+(\Delta_g f-|\nabla f|_g^2)g$ และ linearize บริเวณ flat/uniform state:

$$
\partial_t u \simeq D_*\Delta u+\frac{\lambda}{2}\Delta(2u-h\psi)+\frac{\kappa}{4}\operatorname{tr}_{I}T^{(R)}.
$$

project ลง mode $\psi$ ได้ damping rate $c=(D_*+\lambda)\pi^2=D_*(3-2\eta)\pi^2$. ให้ $\kappa\operatorname{tr}_{I}T^{(R)}/4$ มี projected coefficient $r_T$; ถ้า $c>0$, ODE คือ

$$
\dot a=-ca+\frac{\lambda}{2}\pi^2h+r_T.
$$

โปรแกรมเลือก $c=-\log(0.83)$ ต่อ trial, $h_t=0.42(2b_t^{post}-1)$, parameter effective forcing scale $s\in\{-1,-0.5,0,0.5,1\}$. กำหนด $\lambda/[2(D_*+\lambda)]=s/3$ และ $r_T/c=s(0.04)(2y_t-1)(r_t-q_{y_t,t})$. สัญลักษณ์ $a(t)$ ในส่วนนี้หมายถึง conformal mode ไม่ใช่น้ำหนัก Perelman $a$ ใน Paper V. จึงใช้ recurrence:

$$
a_{t+1}=0.83a_t+0.17s\left[\frac{h_t}{3}+0.04(2y_t-1)(r_t-q_{y_t,t})\right].
$$

ตรึง measure หลัง feedback ภายในหนึ่งช่วง, report อัปเดต belief ก่อน choice แต่ metric mode เปลี่ยนในช่วงถัดไปหลังได้รับ feedback. จาก bound ของสอง source terms และ $a_0=0$, $|a_t|\le0.18$; จึงได้ $\lambda_{\min}(g)\ge e^{-0.72}\approx0.48675>0$. Mode และ positivity นี้เป็นสมบัติเชิงโครงสร้างของ ansatz ไม่ใช่การพิสูจน์เสถียรภาพของ full PDE.

เลือก target $y_0=(d_0,0)$ และ $y_1=(0,d_1)$ เริ่มจาก origin. First-order squared-distance variation รอบ flat metric ให้ $d_g^2(0,y_j)\simeq |y_j|^2+2a|y_j|^2\int_0^1\psi(ty_j)dt$. เขียน

$$
C_t=d_0^2-d_1^2+a_t F(d_0,d_1),
$$

$$
F=-2[d_1^2(1-\operatorname{sinc}d_1)+d_0^2(1-\operatorname{sinc}d_0)],
\quad \operatorname{sinc}(d)=\sin(\pi d)/(\pi d).
$$

Fixed Metric ใช้ $a_t=0.18s$ ทุก trial, Evolving Metric ใช้ recurrence, Utility + History ใช้ $a_t F(0.65,0.65)$ แทน $a_t F(d_0,d_1)$. เมื่อ $s=0$ ทั้งสามมี feature และแบบจำลองเดียวกันโดยสมบูรณ์ ซึ่งมี automated test ตรวจสอบไว้.

**ข้อจำกัดเชิงคณิตศาสตร์:** conformal trace projection ละทิ้ง trace-free components, spatial modes อื่น, transport, nonlinear terms และผล boundary; reinforcement source เป็น closure ที่ตั้งสมมติฐาน ไม่ใช่การคำนวณ full tensor จาก Paper II. Approximate geodesic cost เป็น first order และไม่ได้แก้สมการ geodesic เต็ม. พารามิเตอร์เชิงกายภาพและ mapping ข้างต้นเป็น modeling choices ไม่ใช่ค่าที่ได้รับการประมาณจากมนุษย์จริง.

## 3. Protocol และความเป็นธรรม

- 4 data-generating regimes: Bayesian, RL, nongeometric history, geometry positive control; 240 synthetic participants × 180 trials ต่อ regime = 43,200 trials, รวม 172,800 trials ต่อ seed.
- แบ่ง participant 144 train, 48 validation, 48 test. ใช้ 126 trials แรกของกลุ่ม train และ validation สำหรับ fit/select และ refit เท่านั้น.
- ประเมิน participant-held-out: 48 × 180 = 8,640 observations ต่อ regime; chronological held-out: 192 × 54 = 10,368 observations ต่อ regime. สอง split ไม่ใช่ independent experimental replication ทั้งหมดเพราะมาจาก task generator เดียวกัน.
- แยก prediction/past-feedback update; ใช้ report และ target ปัจจุบันที่รู้ก่อนเลือกเท่านั้น. No future observation leakage; test weights frozen. ทดสอบ causal feature invariance เมื่อ flip current/future outcomes.
- Fixed/Evolving/History ใช้ logistic coefficients 5, grid-selected hyperparameters 4, 60 candidates เท่ากัน, ridge penalty 0.001 เท่ากัน. Bayesian/RL ใช้ coefficients 4, hyperparameters 2, 4/6 distinct candidates ตามลำดับ. ไม่ได้อ้างว่าบังคับให้ทุกคลาสมี flexibility เท่ากันทุกด้าน; คู่หลักเป็น matched ablation.
- เกณฑ์: natural-log held-out log loss, binary Brier, switch accuracy และ balanced switch accuracy. สำหรับ binary action, switch accuracy คือ choice accuracy ที่ recode โดยตัด trial แรกออก ไม่ใช่หลักฐานอิสระ.
- Paired bootstrap 3,000 draws ที่ระดับ participant (resample cluster, ไม่ใช่ trials); CI 95% conditional on fitted models. กำหนด minimum practical gain 0.005 nats/trial เป็นเกณฑ์สาธิต ไม่ใช่ empirical clinical/behavioral threshold. Multiple comparisons exploratory; ไม่ได้ adjust CI หรือประเมิน uncertainty จากการ fit ใหม่.
- ทำซ้ำ seed 20261222, 20261223, 20261224 ด้วย protocol เดิม. ไม่มีปรับ model ตาม test outcome.

## 4. Main run results (seed 20261222)

### 4.1 Held-out log loss — all data-generating regimes

| Synthetic regime | Bayesian Learning | Reinforcement Learning | GIFT Fixed Metric | GIFT Evolving Metric | Utility + History control |
| --- | --- | --- | --- | --- | --- |
| Bayesian control | **0.375307** | 0.399280 | 0.375410 | 0.375410 | 0.375410 |
| RL control | 0.422422 | **0.409261** | 0.411771 | 0.411771 | 0.413508 |
| History control | 0.418427 | 0.430513 | 0.418371 | 0.418371 | **0.414542** |
| Geometry control | 0.452618 | 0.461757 | 0.452004 | **0.437926** | 0.450253 |

ตัวเลขต่ำกว่าดีกว่า; ตัวหนาคือ log loss ต่ำสุดในแถว. แต่ละแถวประเมินข้อมูลชุดเดียวกันสำหรับทุกแบบจำลอง ไม่เปรียบเทียบค่าข้าม regime ว่า regime ใดง่ายกว่าโดยไม่พิจารณาความต่างของตัวกำเนิดข้อมูล.

### 4.2 Geometry control — unseen participants

| Model | Log loss ↓ | Brier ↓ | Switch accuracy ↑ | Balanced switch accuracy ↑ |
| --- | --- | --- | --- | --- |
| Bayesian Learning | 0.452618 | 0.145170 | 79.52% | 72.25% |
| Reinforcement Learning | 0.461757 | 0.148320 | 79.57% | 71.49% |
| GIFT Fixed Metric | 0.452004 | 0.144919 | 79.62% | 72.41% |
| GIFT Evolving Metric | 0.437926 | 0.139804 | 80.61% | 73.88% |
| Utility + History control | 0.450253 | 0.144341 | 79.89% | 72.68% |

### 4.3 Geometry control — future chronological segment

| Model | Log loss ↓ | Brier ↓ | Switch accuracy ↑ | Balanced switch accuracy ↑ |
| --- | --- | --- | --- | --- |
| Bayesian Learning | 0.447623 | 0.143335 | 79.99% | 72.48% |
| Reinforcement Learning | 0.455659 | 0.146223 | 79.66% | 71.31% |
| GIFT Fixed Metric | 0.446665 | 0.142982 | 79.93% | 72.46% |
| GIFT Evolving Metric | 0.430669 | 0.137320 | 80.57% | 73.56% |
| Utility + History control | 0.444475 | 0.142167 | 80.03% | 72.50% |

### 4.4 Paired gains on Geometry control (95% participant bootstrap CI)

| Split | Baseline | Gain (nats/trial) | 95% CI | Decision |
| --- | --- | --- | --- | --- |
| participant-held-out | Bayesian Learning | 0.014692 | [0.011176, 0.018050] | supports meaningful gain |
| participant-held-out | Reinforcement Learning | 0.023832 | [0.019596, 0.027980] | supports meaningful gain |
| participant-held-out | GIFT Fixed Metric | 0.014079 | [0.010696, 0.017390] | supports meaningful gain |
| participant-held-out | Utility + History control | 0.012328 | [0.009312, 0.015343] | supports meaningful gain |
| chronological-held-out | Bayesian Learning | 0.016954 | [0.013896, 0.020149] | supports meaningful gain |
| chronological-held-out | Reinforcement Learning | 0.024990 | [0.021179, 0.028757] | supports meaningful gain |
| chronological-held-out | GIFT Fixed Metric | 0.015996 | [0.012981, 0.019130] | supports meaningful gain |
| chronological-held-out | Utility + History control | 0.013806 | [0.011004, 0.016625] | supports meaningful gain |

Gain = baseline loss − GIFT Evolving loss; บวกหมายถึง Evolving ดีกว่า. เปรียบเทียบหลักคือ Fixed Metric และตัวควบคุม Utility + History. ช่วง CI เป็น paired percentile intervals conditional on training fit.

## 5. Independent simulation-seed replications

| Seed | Baseline | Gain | 95% CI |
| --- | --- | --- | --- |
| 20261222 | GIFT Fixed Metric | 0.014079 | [0.010696, 0.017390] |
| 20261222 | Utility + History control | 0.012328 | [0.009312, 0.015343] |
| 20261223 | GIFT Fixed Metric | 0.017161 | [0.013276, 0.021029] |
| 20261223 | Utility + History control | 0.014935 | [0.011596, 0.018152] |
| 20261224 | GIFT Fixed Metric | 0.014607 | [0.011654, 0.017435] |
| 20261224 | Utility + History control | 0.011939 | [0.009191, 0.014680] |

ในทั้งสาม seed, lower confidence bound ของสอง contrast หลักสูงกว่าเกณฑ์ขั้นต่ำ 0.005 ภายใต้ geometry positive control; ในสาม negative-control regimes ไม่มี meaningful gain เหนือ matched Fixed Metric หรือ History control ตามเกณฑ์เดียวกัน (ดู replication_gains.csv). การทำซ้ำช่วยตรวจสอบ Monte Carlo variation ภายใต้ generator ที่กำหนด ไม่ได้แทน independent human replication.

## 6. Interpretation and falsification

ใน Geometry control ของ seed หลัก Evolving Metric ลด log loss จาก 0.452004 เป็น 0.437926 (3.11% relative reduction), ลด Brier จาก 0.144919 เป็น 0.139804, และเพิ่ม switch accuracy จาก 79.62% เป็น 80.61% (0.99 percentage points). Balanced switch accuracy เพิ่มจาก 72.41% เป็น 73.88%. เมื่ออัตราการ switch จริง 30.95% การทำนายเสมอว่าจะไม่ switch จะถูกประมาณ 69.05% จึงควรอ่าน balanced accuracy ประกอบ.

ข้อสรุปที่รองรับ: benchmark ตรวจพบ structured history × target effect เมื่อสร้างข้อมูลให้มีผลดังกล่าว; ไม่แสดงข้อได้เปรียบจาก geometry โดยอัตโนมัติใน Bayesian/RL/history regimes. การชนะ positive control ซึ่งสร้างด้วยกลไกเดียวกันเป็น engineering sanity check ตามคาด ไม่ใช่ empirical validation.

**Identifiability caveat:** เนื่องจาก choice logit มีพจน์ $w_C a_t F(d_0,d_1)$ แบบชัดเจน แบบจำลอง nongeometric utility ที่ใช้ history × target interaction เดียวกันสามารถให้ probability เหมือนกันทุก trial. จึงไม่อาจยืนยันว่าเรขาคณิตเป็นกลไกที่แท้จริงหรือเหนือกว่า utility/probability ทุกประเภทจาก choice data เพียงอย่างเดียว.

## 7. Next empirical experiment

- วัดพฤติกรรมทางเลือก 2 ตัวและ randomize target directions/distances, รายงานเชิงข้อมูลที่มี reliability ต่างกัน และ outcome feedback.
- Elicit belief ก่อน/หลัง report; ใน block ที่ออกแบบเฉพาะให้แยก report-only effect จาก direct reinforcement (delay feedback และวัด choice หลัง report ที่หลาย time lags).
- Define metric-sensitive prediction a priori: ทิศทางของผลเปลี่ยนตาม target geometry และ delayed response แม้ belief contrast เท่ากัน; กำหนด independent operational measurement ของ distances แทน infer จาก choices เดียวกัน.
- Fit models ตาม protocol, เพิ่ม hierarchical Bayesian, RL with forgetting/context, flexible history × target utility และ equal-weight/full-PDE ablations หากข้อมูลและ numerical solver รองรับ. Calibrate oﬀ-task evidence/target mapping แยกต่างหาก.
- ถ้า CI lower bound ของ log loss gain > minimum meaningful gain ใน held-out humans และ replicate ใน independent cohort/task จึงค่อยพิจารณา evidence of incremental predictive usefulness; ถ้า upper bound ต่ำกว่า threshold แสดงว่าภายใต้ experimental protocol นั้นไม่ได้รองรับ meaningful gain; interval คร่อม threshold คือ inconclusive.
- ทดสอบ model identifiability, numerical discretization และ first-order approximation error ก่อนตีพิมพ์ข้ออ้างเกี่ยวกับ full GIFT.

## 8. Verification

รันโปรแกรมจริงครบสาม seed; self-tests ผ่านด้าน causality, zero-amplitude matched ablation, metric positivity และ score sanity. ทดสอบเส้นทางนำเข้า CSV ด้วย synthetic smoke input. ตรวจคำนวณ log loss, Brier, switch accuracy จาก held-out prediction files ทั้ง 40 metric rows ของ seed หลักและยืนยันว่าทุกรูปแบบใช้ observation ชุดเดียวกัน, participant test และ chronological evaluation ไม่ทับซ้อนกัน, chronological segment เริ่ม trial index 126. พบ floating-point rounding ของจุดแบ่ง 70% (+/− หนึ่ง trial) ระหว่างตรวจสอบและแก้ด้วย integer arithmetic ก่อนรันทั้งสาม seed ใหม่ ผลในรายงานเป็นผลหลังแก้ไขแล้ว.
