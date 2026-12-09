# Revision report for the authors

## 中文概要

本次修订以指定中性分支过程的有限粒子通道方差为主结果，补足停止核、谱系、联合极限与联合通道质量的证明。PRD 风险界依赖受限的谱系信息，基于物理时间轨迹的选择可在一个正概率事件上导致必然漏检。IOWS 的权重在条件期望中守恒，有限阶段的二阶矩另需条件。主文、补充材料和代码使用相同的适用范围。

四个几何对照组均完成 64 次独立运行，切向与单层组的漏检率差为 −7.81 个百分点，95% 区间为 −18.03 至 +1.57 个百分点。固定几何的二维晚分岔设计在测试网格上给出略高的归一化深度，求积敏感性范围跨零。八维直接采样每组 1,048,576 条轨迹，晚移显著改变稀有度，正通道份额变化仍未分辨。两种有限时域基线保留各自停止时间和剩余权重。作者仍须独立核对科学内容、署名、披露及数据公开安排。

## English summary

The main article now proves the exact finite-population path-fraction variance under a specified neutral level process. The supplement distinguishes joint limits and derives a finite-population joint-mass identity for that same process. The pathway resolution diagnostic requires a genealogy that leaves independent reactive edge innovations hidden. A six-root weight event refutes the broader physical-time formulation. The weighted algorithm has separate first- and second-moment conditions, with random realized population and weight.

The new experiment registers independent streams, algorithm costs, censored mass and frozen outcomes before analysis. The primary miss-risk interval spans zero, the planar gate effect has a quadrature-sensitive sign, and the full-space channel fraction is poorly resolved. Full-space hit counts do establish that the two settings have different rarity within the simulated design. Historic studies are identified by their stored data; a cross-score ratio, a reused random buffer and unequal finite horizons are now explicit. The original two simulated reports were unavailable in full. The log below covers every identifiable issue in the plan and project review, including findings generated during this revision.

## Point-by-point response

The status tag refers to the stated proposition. A refuted original proposition is retained here alongside the correction. Evidence paths beginning with work/, audit/ or runtime_logs/ are relative to jcp_revision. Release files and summaries are available within the package. D4 and D5 author-side referee reports give the independent dispositions.

### S1-BC — Stopped first-crossing representation on the specified reachable component

**PROVEN**. Require almost sure absorption, positivity, boundary regularity and seam of zero harmonic measure for classical traces. Location in revision: supplement S1. Evidence: sections and work/A1/day1_math.md. Original tracking: P0-06; S1 mixed problem (Major).

### S2-K — The stopped kernel factorizes in the specified exact-level construction

**PROVEN**. Derive the step survival law and state independence of marks, composed reactive kernels and inherited history. Location in revision: main finite-population theorem. Evidence: work/A1/s2_article.tex and audit/D2_A5_BLIND.md. Original tracking: P0-01; S2.1 (Critical).

### S2-V — Exact finite-population fraction variance in a neutral single-kill process

**PROVEN**. Solve the two-copy covariance equation with the initial and terminal conditions. Location in revision: main finite-population theorem and supplement S2. Evidence: audit/d2_blind_generator.log and work/A1/d3_joint_slots.log. Original tracking: P0-01; S2.1 (Critical).

### S2-E — Equality can hold in degenerate profiles

**PROVEN**. Give equality conditions for rearrangement, retain nonpositive conditional covariance and the terminal-only edge case. Location in revision: main finite-population theorem and supplement S2. Evidence: work/A1/s2_supplement.tex and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-01; S2.1 (Major).

### S2-CLT — Fixed-parameter limiting coefficient from the direct proof

**PROVEN**. Compare against the existing CLT under its observable and continuity assumptions. Location in revision: main finite-population theorem. Evidence: work/prior_work_notes.md and work/A1/s2_article.tex. Original tracking: P0-01; S2 (Major).

### S2-L — Exact probability population and a sufficient condition for joint-limit inversion

**PROVEN**. Separate six regimes, prove the remainder criterion and include an adverse triangular array. Location in revision: main precision subsection and supplement S2. Evidence: work/A1/verification.log and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-02; S2.2 (Major).

### S3-Q — OU commitment identities for specified product dynamics and boundaries

**PROVEN**. Require autonomous longitudinal dynamics and absorbing sections. Location in revision: main commitment geometry and supplement S3. Evidence: work/A3/s3_supplement.tex and audit/d2_scope_rechecks.log. Original tracking: P0-04; S3.1 (Major).

### S3-P — The specified launch has logarithmic success asymptotics

**PROVEN**. Use the correct longitudinal boundary problem and restrict prefactor claims to justified endpoint regimes. Location in revision: supplement S3. Evidence: work/A3/D1_findings.md and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: A5; S3.1 (Major).

### S3-C — A stationary quartic width determines cold-start depth at logarithmic times

**REFUTED**. Replace the original necessity argument by a cold quartic deterministic-clock rescaling and counterexample. Location in revision: main commitment geometry and supplement S3. Evidence: work/A3/s3_supplement.tex and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-04; S3.3 (Major).

### S3-F — A local quadratic-barrier transform supports a local enhancement at positive stiffness

**PROVEN**. Classify the boundary and state finite-start and limiting hypotheses. Global full-SDE matching remains conjectural. Location in revision: main commitment geometry and supplement S3. Evidence: work/A3/check_local.log and audit/d2_scope_rechecks.log. Original tracking: P0-04; S3.4 (Major).

### S3-R — Restricted deterministic-clock phase behaviour

**PROVEN**. Drop the unverified universal power remainder; give leading asymptotics within the stated clock model. Location in revision: main commitment geometry and supplement S3. Evidence: work/A3/s3_supplement.tex. Original tracking: A3; S3.2 (Major).

### S4-G — The broad physical-time genealogy permits certification after conditioning on weights

**REFUTED**. Prove replacement bound on a neutral skeleton and retain explicit six-root failure of the original broad claim. Location in revision: main conditional resolution and supplement S4. Evidence: work/A2/s4_supplement.tex and release/results/e4/conditional_atoms.csv. Original tracking: P0-03; S4.2 (Critical).

### S4-T — The uncapped threshold and scope jointly determine finite-risk qualification

**PROVEN**. Treat absent or unknown share, empty roots, thresholds above one and multiple channels explicitly. Location in revision: main conditional resolution, supplement S4 and release/src/erebus/diagnostics/prd.py. Evidence: runtime_logs/d2_ams_replay.log and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-03; S4.2/S4.6 (Major).

### S4-B — The revised rare-channel allocation prefactor holds at fixed other parameters

**PROVEN**. Give the coefficient at fixed other channels, the budget-clamped optimum of the relaxed surrogate and the feasible integer miss objective separately. Location in revision: supplement S4. Evidence: work/A2/prd_budget_checks.log and work/A2/d2_regression.log. Original tracking: P0-06; S4.1 (Major).

### S4-M — Batch extinction depends on reaching the pre-stage

**PROVEN**. Correct the conditioning for zero and positive pre-stages; drop unverified high-order equivalences. Location in revision: supplement S4. Evidence: work/A2/d2_regression.log and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-06; S4.3/S4.4 (Major).

### S4-H — A sharp-step extinction proxy bounds smooth-profile misses generally

**REFUTED**. Retain an explicit adverse profile and restrict the proxy to model description. Location in revision: supplement S4. Evidence: work/A2/s4_supplement.tex and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-03; S4.5 (Major).

### S5-L — The weighted estimator has a first-moment martingale and separately sufficient finite-stage second-moment bound

**PROVEN**. Give the heavy-tail counterexample; specify independent innovations, positive multipliers and integrable mass. Location in revision: main weighted splitting. Evidence: work/A4/s5_article.tex and audit/D2_A5_G2_DISPOSITIONS.md. Original tracking: P0-05; S5.1 (Major).

### S5-W — Implemented allocation conserves mass in conditional expectation

**VERIFIED**. Describe actual quota, clipping, separate offsets, labels, path propagation, variable count and realized mass. Location in revision: main weighted splitting and supplement S5. Evidence: work/A4/verification.log and work/A4/experiments/regression.log. Original tracking: P0-05; S5.1/S8 (Major).

### S5-P — The population covariance comparison concerns a leading eigenspace on a specified slice

**PROVEN**. Use the conditioned slice mixture, give uniqueness conditions and retain adverse thermalized-bath data. Location in revision: supplement S3 and S5. Evidence: work/A3/s3_supplement.tex and work/A3/check_local.log. Original tracking: P0-04; S5.2 (Major).

### S6-O — Empirical crossing displacement has a restricted discretization interpretation

**PRELIMINARY**. Separate fixed-noise local increment scaling and measured recrossings from any universal pathwise law. Location in revision: supplement S3 and S5. Evidence: work/A3/s3_supplement.tex. Original tracking: P0-04; S6 (Major).

### N-RNG — Revised repeated-generator and per-run replay agree in the tested entry points

**VERIFIED**. Bind buffers to stream identity; fresh adapter per production replicate; preserve original rows and disclose order dependence. Location in revision: main historical comparison and supplement S5. Evidence: release/tests/test_jcp_regressions.py and runtime_logs/d2_ams_replay.log. Original tracking: A4; S7/S8 (Major).

### N-CAP — New runs retain residual and truncation counts or masses and zero denominators

**VERIFIED**. Measure the actual finite horizon and include all registered runs including zero-success cases. Location in revision: main numerical methods and results. Evidence: release/results/e1_e3 and release/results/e2_8d_summary.json. Original tracking: A4; S8 (Major).

### E1 — Tangent lowers the population miss risk relative to unstratified sampling at this design

**INCONCLUSIVE**. Report 2/64 vs 7/64, risk difference interval spanning zero, separate descriptive RMSE, panel and work results. Location in revision: main results Table 2 and Fig. 2. Evidence: release/results/e1_e3_tables and audit/D3_A5_RESULTS_REVIEW.md. Original tracking: P1; E1 (Major).

### E2 — Late bifurcation lowers continuum depth or resolves the sign of the full-space channel-share change

**INCONCLUSIVE**. Report positive planar grid trend and quadrature sensitivity spanning zero; distinguish the controlled change in rarity and the historical confounded comparison. Location in revision: main gate experiment. Evidence: release/results/e2_grid/disposition.json and release/results/e2_8d_summary.json. Original tracking: P1; E2 (Major).

### E3 — Finite-horizon comparators have different targets and measured remaining live mass

**VERIFIED**. Report horizons, force and runtime without eventual-target RMSE ranking. Location in revision: main finite-horizon comparators. Evidence: release/results/e1_e3_tables/arm_summary.json and audit/D3_A5_RESULTS_REVIEW.md. Original tracking: P1; E3 (Major).

### E4 — The exact eligible neutral law and six-root negative control have known grouped risks

**VERIFIED**. Enumerate all 189 groups. Withhold a general certificate from weight-qualified nonneutral observations. Location in revision: main conditional calibration and supplement S4. Evidence: release/results/e4/summary.json and audit/D3_A5_RESULTS_REVIEW.md. Original tracking: P1; E4 (Major).

### JCP — The article, companion supplement and reproducibility package are integrated technical artifacts

**VERIFIED**. Use a full computational-physics article with direct proof, comparable estimands, failure cases and independently reviewed records. Location in revision: main and supplementary PDFs. Evidence: runtime_logs and audit. Original tracking: P2; whole manuscript (Major).

### REV-SRC — Verbatim response coverage for both prior simulated referee reports

**INCONCLUSIVE**. The two original reports are unavailable. Cover all identifiable plan excerpts and new findings; full original-text correspondence stays open. Location in revision: revision report. Evidence: PLANS.md and baseline/inventory.json. Original tracking: Plan sec. 1, 9 (Scope).

### N-CMP — Historical within-score observed ratios are 6.25 and 6.33 for the two score choices

**VERIFIED**. Replace the cross-score 8.33 comparison with four numerators, common denominators, costs and score descriptions. Location in revision: main historical comparison. Evidence: audit/D1_JCP_SKILL_APPLICATION.md and data/raw/day3_model2. Original tracking: A5 skill application; main.tex line 114 (Minor).

### D4-01 — The variance surrogate optimum is clipped to the feasible budget interval

**PROVEN**. Apply the lower and upper clamp, separate the fixed-budget saturation from the unconstrained rare-channel prefactor, and record infeasibility. Location in revision: supplement S4.3. Evidence: checks/check_allocation_bounds.py; evidence/D4_FULL_DEEP_REVIEW_EN.md. Original tracking: D4 independent and author-side review (Major (auxiliary)).

### D4-02 — The exponential floor for weight .03 is a real effective count of 99.85774245

**VERIFIED**. Use the integer threshold 100 only for equal-weight root counts; recover the archived per-setting denominators. Location in revision: supplement S5.3. Evidence: checks/check_allocation_bounds.py and evidence/d4_scope_checks.log. Original tracking: D4 independent and author-side review (Minor/verification).

### D4-03 — An integrable initial mass suffices for the stated finite-stage first-moment argument

**PROVEN**. Specify deterministic finite initial mass or finite expectation of random initial mass, and retain a separate second-moment condition. Location in revision: main weighted splitting. Evidence: sections/s5_article.tex and evidence/D4_FULL_DEEP_REVIEW_EN.md. Original tracking: D4 independent and author-side review (Minor/verification).

### D4-04 — Reported effective counts use terminal success weights grouped by founding root

**VERIFIED**. Specify when and how the two populations of founding lineages are evaluated. Location in revision: main finite-horizon comparison. Evidence: results/e1_e3_tables/arm_summary.json. Original tracking: D4 independent and author-side review (Minor/verification).

### D4-05 — Out-of-tree package validation of all registered files, summaries and the PDF build

**VERIFIED**. Freeze sources, create the complete manifest and verify an independent copy with separate build outputs. Location in revision: reproduction report. Evidence: D5 acceptance logs and final revision audit. Original tracking: D4 independent and author-side review (Minor/verification).

### D4-EDIT — Article and supplement identify the correct moment, covariance reference and direct-path denominator

**VERIFIED**. Specify normalized variance, correct the PCA section reference and retain four-point covariance errors, and give the positive hit probability difference per launch. Location in revision: main methods and gate results; supplement S5. Evidence: results/e2_8d_summary.json; evidence/pca_cleanroom_results.json. Original tracking: D4 independent and author-side review (Minor/verification).

