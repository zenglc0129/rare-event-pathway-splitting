# Historical reproducibility and reference audit

The original adapter and the archived repaired adapter were each executed in a fresh Python process with the same historical 801² committor and four Euler-step calls. Deterministic exploratory seeds 1861 and 1862 jointly produced a direct test of predecessor dependence. In the original adapter, the first step for seed 1862 ended at `(−.55317128565,−.19727750636)` after seed 1861. Two fresh-adapter runs for seed 1862 both ended at `(−.54192641244,−.19565135890)`. The archived repaired adapter reached this second point in both orders. The original experiment driver constructs a score-specific adapter outside its seed loop and can skip completed method checkpoints. Replacing the per-run generator did not invalidate unused normals on the original adapter. This demonstrates order-dependent replay. The sign or size of a bias or inter-run covariance cannot be inferred from four steps.

Reaggregating the four archived 80-row files gave positive-channel misses of 25 for grid-score AMS, 4 for grid-score IOWS, 19 for perturbed-score AMS and 3 for perturbed-score IOWS. Every row satisfied `p_plus_hat=p_hat*w_plus_hat` to the prespecified numerical tolerance. The archive contains 320 nominal ensemble rows for this comparison, with 80 distinct named seeds within each method. Their row-level arithmetic is reproducible. Historical isolation of the underlying full runs remains compromised by the buffer. All mean probabilities, channel variances, work and input-file hashes are in `t05_buffer_original.json`; the corrected single-step test and reaggregations are in `t05_buffer_revised.json`.

The old data scan read 265 JSON files in each of the original `data/raw` and the archived `inputs_readonly/release/data/raw` directories. Sorted path/hash indices were identical and each held 3,697 distinct integer seed fields. Testing those IDs and all old registered allocations left zero overlaps in all five proposed formal, spare, reference and analysis blocks. This census excludes unrecorded randomness and does not establish independence for the historical buffer implementation.

## Planar reference at D=.060 and delta=.20

The independent central-difference calculation used `[-1.8,1.8] × [-2,2]`, reflected normal ghosts on each outer wall, disks of radius .20 centered at `(±sqrt(.98),−.20)`, and deterministic launch `(−.55,−.20)`. The even longitudinal potential sets the total committor to .5 on `x=0`. The positive left-domain solution takes the total committor on the positive half of that seam, zero on its negative half, and half its value on the single `y=0` seam node. We independently solved the total and marked left-domain boundary problems on 301². On both larger grids, we interpolated the archived FP64 solution arrays with independent bilinear weights, checked boundary values and applied an independently assembled full stencil to all free nodes.

| Grid | `p` | `p+` | `w+` | `−log p` | Recomputed depth |
|---:|---:|---:|---:|---:|---:|
| 301² | 0.0000727869752190 | 0.00000216618316158 | 0.029760587730 | — | — |
| 601² | 0.0000737952828437 | 0.00000224444565122 | 0.030414486736 | 9.514215747 | 3.043144817132 |
| 801² | 0.0000738819479567 | 0.00000225419516043 | 0.030510770530 | 9.513042036 | 3.035628778522 |

For commitment profiles, the archived calculation normalized positive adjoint fluxes on a strided 101 × 201 half-grid. The independent calculation solved three forward Dirichlet problems per pre-seam threshold, with boundary values `1, chi, chi²`, followed by launch interpolation, conditional moment division and integration on log level. It used the archived grid approximation to `chi`, the same 32-level rule, and `phi=1` once the seam is reached. On 601² the largest normalized-profile ordinate difference was `4.52e−13`. The archived 801² profile ordinates had not been exported; we rebuilt the threshold rule independently, reproducing its scalar depth to `1.7e−12`. Shared fields, strided geometry and quadrature are shared sources of error between the two methods.

Using 801² as the comparison denominator, the 601-to-801 relative changes were about 0.117% for `p`, 0.433% for `p+`, 0.316% for `w+` and 0.248% for depth. Under the independently assembled stencil, the 801² maximum residuals were `3.59e−11`, `6.14e−12` and `6.59e−12` for total, positive and negative committors. The disk Dirichlet and marked seam residuals were zero, the total seam deviation from .5 was `7.62e−14` and the mark conservation defect was `3.39e−15`. These discrete residuals measure the linear equations on their masked domains. The observed mesh changes also include effects of the disk masks and channel ratio, with no rigorous continuum bound on the profile, gradients or depth. The 601² depth of 3.043 must be labeled with its own mesh when displayed next to an 801² launch probability.

The combined 301² solve, two residual checks and two forward-profile calculations took 5.51 seconds at one CPU thread; Windows process peak working set was 268,296,192 bytes. `t07_old_grid.py` and `t07_old_grid.json` contain the implementation and all measured results. Original and repaired replay commands used `NUMBA_DISABLE_JIT=1`, FP64 and one thread; each executed the actual numerical adapter function with the original kernel body. The old 80-run simulations were not rerun. The numerical-grid audit shares no solver code with the historical implementation.

Run the seed census, separately selected adapter variants and PDE audit from the project parent with limited BLAS threads, `CUDA_VISIBLE_DEVICES=-1` and `PYTHONDONTWRITEBYTECODE=1`:

```powershell
$a='JCP_REVISION_20261208_2018/analysis'
$p='jcp_revision/.runtime/Scripts/python.exe'
& $p -B "$a/t05_seed_audit.py"
$env:NUMBA_DISABLE_JIT='1'
& $p -B "$a/t05_historical_rows.py" original
& $p -B "$a/t05_historical_rows.py" revised
& $p -B "$a/t07_old_grid.py"
```
