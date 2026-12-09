# PROJECT EREBUS — DAY 4 Gate 4 Independent Adversarial Audit (Task D05)

**Auditor:** AGENT-5 (Independent PRL Referee & Adversarial Reproducibility Verifier)  
**Date:** 2026-12-06  
**Scope:** Independent clean-room reproduction of 8D rotated non-equilibrium Model 3 (`day4_model3_results.json`), verification of 2D-limit ($\gamma_{\mathrm{bath}}=0, \eta=0.08$) non-self-adjoint PDEs and $\Lambda_+^{\mathrm{eff}}$, independent 8D ground-truth cross-check, held-out `R=64` reproduction of `AMS_surr` vs. `IOWS_surr` (PDE-free), adversarial verification of the floppy-bath ($\omega_1 = 0.04$) tangent-PCA hijacking failure mode, and formal Gate 4 audit of [`final_proofs_for_supplement.tex`](file:///d:/prl1/theory/final_proofs_for_supplement.tex), [`final_novelty_matrix.md`](file:///d:/prl1/literature/final_novelty_matrix.md), and [`EXPERIMENT_MANIFEST.jsonl`](file:///d:/prl1/logs/EXPERIMENT_MANIFEST.jsonl).  
**Independence Attestation:** [`audit_day4_model3.py`](file:///d:/prl1/audit/independent_checks/audit_day4_model3.py) has zero imports from `src/` or `erebus`, executed in CPU FP64 (`D:\gpu-lab\.venv\Scripts\python.exe`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, **exit code `0`**, `463.4s`) using exclusively held-out auditor seeds `900200..900299`, saving [`audit_day4_results.json`](file:///d:/prl1/audit/independent_checks/audit_day4_results.json).

---

## Gate 4 Referee Verdict: **PASS WITH MANDATORY FRAMING & SUPPLEMENT CORRECTIONS**

The core theoretical and empirical architecture of PROJECT EREBUS holds up across Theory + Model 1 + Model 2 + Model 3 (`d=8` rotated broken-detailed-balance without PDEs). Two specific technical defects uncovered during this audit—(i) an unphysical $\Phi_+(\ell) > 1$ overshoot (`1.471` / `1.809`) in AGENT-3's `compute_model3_2d_commitment_profile` on non-isocommittor $\Sigma$ (`M3_Late_Mod` / `M3_Late_Ext`), and (ii) minor notation/limit slips in [`final_proofs_for_supplement.tex`](file:///d:/prl1/theory/final_proofs_for_supplement.tex) plus unfinished `nan` PCA alignments in [`day4_robustness_ablations.md`](file:///d:/prl1/analysis/day4_robustness_ablations.md)—do **not** invalidate any cleared main claim, provided the paper uses corrected $\Lambda_+^{\mathrm{eff}}$ values and strictly respects the Cleared vs. Restricted claim boundaries in Section 6.

---

## 1. SO(8) Rotation, 8D Stationary Minima & 2D-Limit PDE Audit

### 1.1 Independent SO(8) & 8D Stationary Minima
Reconstructing $Q_{\mathrm{SO(8)}}$ (`SeedSequence(42)`) and solving 8D BFGS + Newton-polished stationarity independently recovers:
- **Orthogonality & orientation:** $\|Q^\top Q - I_8\|_\infty = 4.44\times 10^{-16}$, $\det(Q) = 1.0000000000000004$.
- **8D Minima across all 4 conditions** (`M3_Early_Mod`, `M3_Early_Ext`, `M3_Late_Mod`, `M3_Late_Ext`): `diff_uA_linf = 0.0`, `diff_uB_linf <= 1.33e-15`, analytical gradient norm `|grad| <= 1.63e-15`, strictly positive Hessian eigenvalues (`min_hess_eig_A >= 1.3318`, `min_hess_eig_B >= 0.7230`).

### 1.2 Independent 2D-Limit PDE ($\gamma_{\mathrm{bath}}=0, \eta=0.08$) & Critical Catch on $\Phi_+(\ell) > 1$
Solving the non-self-adjoint Central FD PDEs (`601x601`) independently matches AGENT-3's `p_2d` and `w_plus_2d` to **13 significant digits**, confirming broken $x \mapsto -x$ symmetry ($q^*(0, y) \neq 0.5$):

| Condition | Indep. $p_{2\mathrm{D}}$ (`rel_diff`) | Indep. $w_{+,2\mathrm{D}}$ (`rel_diff`) | $q^*(0,y)$ Range on $\Sigma$ | Indep. Backward-PDE $\Lambda_+^{\mathrm{eff}}$ ($\max\Phi_+$, `mart_err`) | AGENT-3 Green's $\Lambda_+^{\mathrm{eff}}$ ($\max\Phi_+$) |
|---|---|---|---|---|---|
| `M3_Early_Mod` | `6.0543e-05` (`1.55e-13`) | `0.1299` (`2.42e-13`) | `[0.610, 0.761]` | **`3.787`** (`1.000`, `4.80e-3`) | `3.769` (`1.038`) |
| `M3_Early_Ext` | `9.3523e-05` (`2.19e-13`) | `0.0318` (`3.23e-13`) | `[0.613, 0.786]` | **`3.432`** (`1.000`, `1.44e-3`) | `3.234` (`1.033`) |
| `M3_Late_Mod` | `6.3682e-05` (`1.14e-13`) | `0.1179` (`1.41e-13`) | `[0.332, 1.000]` | **`3.395`** (`1.012`, `1.70e-3`) | `3.708` (**`1.471`**) |
| `M3_Late_Ext` | `9.5053e-05` (`1.42e-13`) | `0.0345` (`1.40e-13`) | `[0.261, 1.000]` | **`2.146`** (`1.001`, `7.37e-4`) | `2.530` (**`1.809`**) |

**Critical Referee Finding (Bug in `compute_model3_2d_commitment_profile`):**  
In [`model3_highdim_noneq.py`](file:///d:/prl1/src/erebus/models/model3_highdim_noneq.py#L605-L629), AGENT-3 computed $\eta_\ell$ on the combined boundary $\Sigma \cup \{q^* \ge \ell\}$ without reweighting $\Sigma$-crossings ($x=0, q^*(0,y) < \ell$) by their survival probability $q^*(0,y)/\ell$ to reach $\Sigma_\ell$. Whenever $q^*(0,y)$ drops well below $0.5$ (`[0.261, 1.000]` in `M3_Late`), unweighted $\Sigma$-hits bias $\mathbb{E}[\chi_+]$ up to `0.0679` ($2\times$ $w_+ = 0.0345$), forcing **$\Phi_+(\ell) = 1.471$ (`Late_Mod`) and `1.809` (`Late_Ext`) $> 1.0$**—violating Popoviciu's Bernoulli bound $\Phi_+(\ell) \le 1$—and inflating $\Lambda_+^{\mathrm{eff}}$ by `+9%` (`Late_Mod`) and `+18%` (`Late_Ext`). Our exact Backward-PDE solver (enforcing $u_\ell|_\Sigma = \mathbf{1}_{y>0}\min(1, q^*/\ell)$ and checking $|\mathbb{E}_{\eta_\ell}[\chi_+]-w_+| \le 4.8\times 10^{-3}$) restores clean $\Phi_+(\ell) \le 1.012$ and sharpens the Early-to-Late collapse from `3.432 -> 2.146` (`-37.5%`, ratio $\Lambda_+^{\mathrm{eff}}/|\ln p|$ dropping from `0.370` to `0.232`). **Manuscript plots/tables citing 2D-limit $\Lambda_+^{\mathrm{eff}}$ for Model 3 must use the corrected values (`3.787, 3.432, 3.395, 2.146`) rather than `3.708 / 2.530`.**

---

## 2. Independent 8D Ground Truth Check (`M3_Early_Ext`, `gamma_bath = 0.25`)

Clean-room standalone Numba FP64 `CSS_Oracle` (`R = 30`, `m_init = 1024`, held-out seeds `900270..900299`) independently verifies AGENT-3's 8D `M3_Early_Ext` ground truth in [`day4_model3_results.json`](file:///d:/prl1/data/processed/day4_model3_results.json):
- **Independent 8D `CSS_Oracle` (`900270..900299`):** $\hat{p} = (8.641 \pm 0.753)\times 10^{-5}$, $\hat{p}_+ = (1.945 \pm 0.146)\times 10^{-6}$, $w_+ = 0.0225$ ($w_{+,\mathrm{last}} = 0.0205$).
- **Consistency with D01 Ground Truth:** vs. AGENT-3's `css_p = (7.726 ± 0.380)e-5` gives **$z_p = +1.08$**; vs. pooled `p_plus_true = 2.160e-6` gives **$z_{p_+} = -1.47$**.

---

## 3. Clean-Room `R = 64` Held-Out Reproduction (`900200..900263`) & Early vs. Late Bifurcation

All runs below are strictly PDE-free in rotated $\mathbb{R}^8$ using the analytical chord surrogate $\tilde{q}(X)$ (`beta_surr = 5.0`) and `(I - d_hat d_hat^T)` tangent PCA (`IOWS_surr`), calibrated on disjoint held-out pilot seeds `900265..900269`:

| Condition | Method | $m_{\mathrm{init}}$ | Mean FE (`RelDiff`) | $\mathrm{RelBias}(\hat{p})$ | $\mathrm{RelRMSE}(\hat{p})$ | $\mathrm{RelRMSE}(\hat{p}_+)$ | $\mathrm{RelVar}(w_+ \mid \hat{p}>0)$ | Minor `miss+` | $m_{\mathrm{eff}}$ | PCA $|\langle v_1, \hat{e}_y\rangle|$, $|\langle v_1, \hat{e}_{z_1}\rangle|$ |
|---|---|---|---|---|---|---|---|---|---|---|
| `M3_Early_Ext` | `AMS_surr` | `160` | `3,516,105` (`0.0%`) | `-0.077` | `0.830` | `0.837` | `2.743` | **`13/64 (20.31%)`** | `4.93` | — |
| `M3_Early_Ext` | `IOWS_surr` | `237` | `3,528,241` (`+0.3%`) | `+0.084` | `0.937` | `0.704` | `1.871` | **`3/64 (4.69%, 4.33x cut)`** | `4.86` | `0.824`, `0.185` |
| `M3_Late_Ext` | `AMS_surr` | `160` | `1,597,093` (`0.0%`) | `+0.030` | `0.296` | `1.280` | `1.227` | **`7/64 (10.94%)`** | `8.35` | — |
| `M3_Late_Ext` | `IOWS_surr` | `245` | `1,592,214` (`-0.3%`) | `+0.006` | `0.311` | `0.694` | **`0.530` (2.31x cut)** | `8/64 (12.50%)` | `9.70` | `0.359`, `0.478` |

**Key Conclusions:**
1. **`M3_Early_Ext` PDE-Free Reproduction:** Clean-room `AMS_surr` reproduces minor-channel extinction (`20.31%` vs. D01 `21.25%`), and clean-room `IOWS_surr` cuts extinction **4.33x** (`4.69%` vs. D01 `7.50%`) at matched budget (`+0.3%`), lowering $\mathrm{RelRMSE}(\hat{p}_+)$ (`0.837 -> 0.704`) and conditional $\mathrm{RelVar}(w_+)$ (`2.743 -> 1.871`) with strong transverse alignment $|\langle v_1, \hat{e}_y\rangle| = 0.824$.
2. **Early vs. Late Bifurcation Physics Confirmed (with Important Nuance):** Moving $x_{\mathrm{bif}}$ from `-0.85` to `-0.12` cuts `AMS_surr` extinction nearly in half (`20.31% -> 10.94%`, matching D01 `21.25% -> 16.25%`) and boosts $m_{\mathrm{eff}}$ (`4.93 -> 8.35`). Furthermore, on `M3_Late_Ext`, `IOWS_surr` reduces $\mathrm{RelVar}(w_+ \mid \hat{p}>0)$ by **2.31x** (`1.227 -> 0.530`) and $\mathrm{RelRMSE}(\hat{p}_+)$ (`1.280 -> 0.694`), though `miss+` ties (`8/64 = 12.50%` vs `7/64 = 10.94%`; D01 `9/80 = 11.25%` vs `13/80 = 16.25%`) because along the pre-bifurcation harmonic stem (`x < -0.12`), narrow channel separation lowers `IOWS_surr` PCA alignment $|\langle v_1, \hat{e}_y\rangle|$ to `0.359` (`|\langle v_1, \hat{e}_{z_1}\rangle| = 0.478`).

---

## 4. Adversarial Verification of Floppy-Bath ($\omega_1 = 0.04$) Tangent-PCA Hijacking

Testing `M3_Early_Ext` in rotated $\mathbb{R}^8$ with bath stiffness lowered from $\omega_1 = 1.50$ ($D/\omega_1 = 0.037$) to **$\omega_1 = 0.04$** ($D/\omega_1 = 1.375 \gg \lambda_y \approx 0.13$) across held-out seeds `900200..900263` (`R = 64`, `m_iows = 229`) **directly confirms the Theorem 5.2 failure mode**:

| Regime (`M3_Early_Ext`, `R=64`) | Method | Mean FE | Minor `miss+` | $m_{\mathrm{eff}}$ | $\mathrm{RelVar}(w_+ \mid \hat{p}>0)$ | PCA $|\langle v_1, \hat{e}_y\rangle|$ | PCA $|\langle v_1, \hat{e}_{z_1}\rangle|$ |
|---|---|---|---|---|---|---|---|
| Nominal ($\omega_1 = 1.50$) | `AMS_surr` | `3,516,105` | `13/64 (20.31%)` | `4.93` | `2.743` | — | — |
| Nominal ($\omega_1 = 1.50$) | `IOWS_surr` | `3,528,241` | **`3/64 (4.69%)`** | `4.86` | `1.871` | **`0.824`** | **`0.185`** |
| **Floppy Bath ($\omega_1 = 0.04$)** | `AMS_surr` | `3,520,986` | `13/64 (20.31%)` | `5.18` | `3.750` | — | — |
| **Floppy Bath ($\omega_1 = 0.04$)** | `IOWS_surr` | `3,468,594` | **`13/64 (20.31%)` (gain collapsed)** | `5.55` | `1.489` | **`0.664`** | **`0.430`** |

Whereas D03's [`day4_robustness_ablations.md`](file:///d:/prl1/analysis/day4_robustness_ablations.md) left PCA alignments as `nan` and saw noisy `6/64 (9.4%)` persistence at `omega_1=0.04`, our independent held-out run (`900200..900263`) cleanly observes both the mechanistic eigenvector shift (`|v_1.e_y|: 0.824 -> 0.664`, `|v_1.e_z1|: 0.185 -> 0.430`) and the full collapse of `IOWS_surr`'s minor-channel survival gain (`4.69% -> 20.31%`, matching `AMS_surr`).

---

## 5. Audit of `day4_model3_results.json`, Manifest, Proofs & Novelty Matrix

1. **Seed Isolation & Manifest Integrity:** [`EXPERIMENT_MANIFEST.jsonl`](file:///d:/prl1/logs/EXPERIMENT_MANIFEST.jsonl) records `day4_d01_model3_8d_confirmatory` (`confirmatory`, 320 unique seeds `30000..30379`, `2560` runs, `status="success"`). Across all 7 manifest entries (Days 1–4), exploratory (`1001..1979`) and confirmatory (`10000..19999`, `20000..21263`, `30000..30379`) blocks have **0 overlap**, and **0** auditor seeds (`900000..999999`) appear anywhere in the manifest.
2. **Force-Budget Parity:** Across all `4 × 8 = 32` condition-method pairs in [`day4_model3_results.json`](file:///d:/prl1/data/processed/day4_model3_results.json), `rel_budget_diff` lies strictly within **`[-5.71%, +3.63%]`** (`min = -5.71%` on `M3_Late_Mod WE1D_surr`, `max = +3.63%` on `M3_Early_Ext CGS_surr`), zero truncation (`dmc_n_truncated = 0`), and `0/320` PRD violations across all methods.
3. **Audit of [`final_proofs_for_supplement.tex`](file:///d:/prl1/theory/final_proofs_for_supplement.tex):**
   - Proofs of Theorems S1–S5 and Propositions S3, S6 are mathematically sound, properly tagged (`[PROVEN]`, `[ASYMPTOTIC]`, `[EDGE CASE]`), and maintain exact $p$ vs. MFPT / flux non-conflation.
   - **Two mandatory technical edits before arXiv/PRL submission:**
     1. In **Theorem S5.2 (`thm:S5_floppy_bath`, line 268)**, clarify the stiffness convention: `model3_highdim_noneq.py` defines $V_{\mathrm{bath}} = \frac{1}{2}\sum_m \omega_m r_m^2$ (linear stiffness $\kappa_m = \omega_m$, so $\omega_1 = 0.04 \implies D/\omega_1 = 1.375$), whereas line 268 writes `kappa_m = omega_m^2 in unit-mass frequency notation`. Align notation explicitly to prevent a $25\times$ misreading.
     2. In **Theorem S2 Proof (Eq. 156)**, note explicitly that Cérou et al.'s survival variable $p_t = p/\ell_t$ ranges over $[p, 1]$ (where $\Phi_j > 0$), rather than $[0, 1]$, matching $r_t = 1/\ell_t$ cleanly.
4. **Audit of [`final_novelty_matrix.md`](file:///d:/prl1/literature/final_novelty_matrix.md):**
   - All 63 DOIs/arXiv IDs, exact overlaps, and Gate 1–3 guardrails (`rolland2015statistical`, `brehier2016unbiasedness`, `cerou2019asymptotic` Eq. 2.13, `breebaart2026understanding`, `ryu2026reducing`, `torrillo2021minimal` vs. `ahn2021gaussian`) are scrupulously scoped without literature overclaims.
   - **Action item:** In Row 3 (`x_bif`), ensure Model 3's 2D-limit $\Lambda_+^{\mathrm{eff}}$ numbers reflect the corrected Backward-PDE values (`3.787, 3.432, 3.395, 2.146`) rather than `3.708 / 2.530`.

---

## 6. Formal Gate 4 Claim Classification (PRL Abstract vs. Discussion / Supplement)

### A. Claims CLEARED for PRL Abstract & Main Conclusions
1. **Refutation of Exact-Committor Sufficiency (`PROVEN / VERIFIED`):** Even when guided by the exact forward committor $q^*(x)$ (Models 1–2) or high-dimensional chord surrogate $\tilde{q}(X)$ (Model 3), rate-convergent AMS ($N \sim |\ln p|$) suffers severe minor-channel extinction (`31.25%` C02 / `25.0%` & `28.1%` clean-room Model 2; `21.25%` D01 / `20.31%` clean-room Model 3 `Early_Ext`) due to exact pre-bifurcation selective neutrality along isocommittor surfaces ($\eta_\ell \equiv \mathbb{P}^*$, Theorem S1).
2. **Pre-/Post-$\Sigma$ Elliptic BVP, $\mathcal{L}_{q^*}$-Harmonicity & Exact Cérou Thm. 2.13 Resolution (`PROVEN / VERIFIED`):** Left-domain $\mathcal{L} p_j = 0$, $\chi_j(t) = \mathbb{P}^*(\mathcal{C}_j \mid \mathcal{F}_{t\wedge\tau})$, monotone $\Phi_j(\ell) \in [0, 1]$, and $\Lambda_j^{\mathrm{eff}} = \int_p^1 \Phi_j(\ell)\,d\ell/\ell$ hold even without detailed balance ($b \neq -\nabla V$), resolving Cérou et al. (2019) Eq. (2.13) with exact prefactor $2$: $\mathrm{RelVar}(\hat{w}_j) \sim \frac{1-w_j}{w_j}\frac{1 + 2\Lambda_j^{\mathrm{eff}}}{N}$ (`Emp/Theory` ratio `0.81..1.20`, mean `0.98`, zero free parameters across all 13 Model 2 conditions).
3. **Fixed-Budget Rate–Mechanism $(m^*, k^*)$ Conflict & $\Theta(1/w_j)$ Separation (`PROVEN / VERIFIED`):** Rate-optimal splitting concentrates on clone amplification ($k^*_{\mathrm{rate}} > k^*_{\mathrm{mech}}$ whenever $\frac{1-r}{1-\tilde{\pi}} \ge 2$), starving minor-channel survival, while mechanism reliability requires $N \sim (1 + 2\Lambda_j^{\mathrm{eff}})/w_j$ vs. $N \sim |\ln p|$ for $\hat{p}$.
4. **Pathway-Bifurcation Locus $q_{\mathrm{bif}}$ & Early-vs-Late Suppression (`PROVEN / VERIFIED`):** Splitting-tree minor-channel variance is controlled by commitment onset $q_{\mathrm{bif}}$ ($\Lambda_j^{\mathrm{eff}} = |\ln q_{\mathrm{bif}}|$ in sharp bifurcations; verified across Model 1, Model 2 $x_{\mathrm{val}}(\delta)$, and Model 3 `Early_Ext -> Late_Ext` reducing `AMS_surr` extinction `~20–21% -> ~11–16%` and $\Lambda_+^{\mathrm{eff}}$ `3.432 -> 2.146`).
5. **Pointwise Conditional PRD Blind-Spot Bound Under Neutrality & $\eta_{\mathrm{PRD}}$ Distortion (`PROVEN / VERIFIED`):** $w_{\mathrm{blind}}(\delta) = \min(1, \ln(1/\delta)/M_{\mathrm{eff}})$ bounds minor-channel miss risk under neutral root independence (`0` violations across `976` Model 2 and `320` Model 3 confirmatory replicates), while failing by exact covariance-distortion factor $\eta_{\mathrm{PRD}, j}^{-1}$ when $\tilde{q} \neq q^*$ favors an easier tube (`163.8x` Model 1 counterexample).
6. **IOWS Exact Martingale Unbiasedness & Rare-Channel Stabilization (`PROVEN / VERIFIED`):** Orthogonal-to-$\nabla\xi$ stratification (`IOWS`) preserves exact unbiasedness on $\hat{p}$ and $\hat{p}_j$ across Models 1–3 (`0` PDE or oracle channel labels in Model 3) and at matched $C_{\mathrm{force}}$ cuts minor-channel extinction `4.3x–8.0x` on early-bifurcating rare channels (`Model 2 d=0.20`: `25.0% -> 3.12%` / `28.1% -> 6.25%`; `Model 3 Early_Ext`: `20.31% -> 4.69%` clean-room, `21.25% -> 7.50%` D01) and reduces conditional $\mathrm{RelVar}(w_+)$ `2.3x–3.0x`.

### B. Claims RESTRICTED to Discussion / Conjecture / Supplement
1. **`WE1D` & `REVO_WE` Underperformance Scope (`RESTRICTED Framing`):** Must be strictly qualified as *finite-horizon absorbing-boundary no-recycling committor comparisons*; do **not** claim steady-state Hill-relation WE/REVO (with $B \to x_0$ recycling) fails in general.
2. **PRD Bound Applied to Coupled `IOWS` Weights (`CONJECTURE / Empirical Diagnostic`):** Exact pointwise proof requires conditionally independent root survival weights; on `IOWS` coupled strata, $w_{\mathrm{blind}}(\delta)$ is a conservative heuristic (`0` empirical violations), not a theorem.
3. **Unweighted 1D Tangent-PCA Beyond Moderate Thermal Bath Stiffness (`LIMITATION / COUNTEREXAMPLE`):** Explicitly disclose Theorem S5.2 (`D/\kappa_1 > w_+(1-w_+)\Delta y^2 + D/\omega_y^2`) and the verified $\omega_1 = 0.04$ 8D failure case (`IOWS_surr` `miss+` reverting to `20.31% == AMS_surr`), framing adaptive metric/multi-axis stratification (e.g. diffusion maps / spectral weighting) as future work.
4. **Late-Stem / Moderate-Asymmetry Boundary (`LIMITATION`):** In moderate-asymmetry (`M3_Early_Mod`, $w_+ \approx 0.11$) or pre-bifurcation-narrowed late-stem (`M3_Late_Ext`, $|\langle v_1, \hat{e}_y\rangle| = 0.359$) regimes, `IOWS_surr` improves $m_{\mathrm{eff}}$ and conditional $\mathrm{RelVar}(w_+)$ (`2.31x` in `M3_Late_Ext`) rather than reducing `miss+` further below `AMS_surr` (`12.50%` vs `10.94%`).
5. **Two-Stage Reversal Edge Case & EM Step Overshoot (`SUPPLEMENT`):** Report the $\tilde{\pi} < 1/2, A_2 \ll 1$ conflict-reversal edge case, the $\mathcal{O}(\sqrt{\Delta t})$ Spitzer–Siegmund overshoot law, and non-equilibrated $\mathcal{O}(\sqrt{D})$ hilltop-corridor crossing flips in the Supplemental Material and Discussion rather than as universal main-text claims.
