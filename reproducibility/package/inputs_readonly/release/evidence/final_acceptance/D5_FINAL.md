# D5-A4 final candidate verification

**Disposition — passed for the supplied candidate.** The SHA-256 of `SHA256SUMS` is `0317e74934a423d97ea6cd163e85b5035b706cb10b3b9a6ceec229cefc7bdb9d`. The original and external copy each contained exactly the 1,152 listed payload files and the manifest. Every file digest matched before and after the release verifier, TeX builds and figure regeneration. Independent set enumeration included dotfiles, bytecode and cache directories if present, rejected reparse points, and found zero missing or extra files. The first custody run started at 11:25:04 UTC on 2026-12-08. The post-run custody check ended at 11:28:24 UTC.

The verifier and the two builds ran once against `E:/Temp/erebus-d5-en_5s_f9/candidate`. All generated files went to sibling directories. The revision's Python 3.12.10 provided installed dependencies. The verifier ran CPU single-threaded with CUDA hidden. A separate import check located the adapter, PRD and 8D kernel modules under the external `candidate/src`. The offline build used local Tectonic 0.17.0+20260731 and Latin Modern fonts. Commands and environment are recorded in `D5_PRE.md` and `D5_PRE_ENV.json`.

## Measured outcomes

| Operation | Exit | Result |
|---|---:|---|
| Source and copied manifest, before and after execution | 0, 0 | 1,152/1,152 bytestring digests matched in each tree on both passes |
| `verify_release.py --manifest` | 0 | 11:25:33.932–11:26:11.001 UTC, 37.07 s. All ten subprocesses passed, including `budget_bounds` and five source regression tests. Four regenerated summary files matched their frozen counterparts. |
| Main and supplement offline build | 0, 0 | 3.06 s and 2.78 s respectively. Final cross-references and bibliography checks passed in both. Combined wrapper 6.10 s. |
| Reference figure and confirmatory evidence figure | 0, 0 | 3.25 s and 2.51 s respectively. The reference figure includes 88 vector drawing groups and four raster image resources. The evidence figure contains 91 vector drawing groups and zero raster images. |
| Saved-record audit with A4's separate validation script | 0 | 384 complete ensemble runs, 52 level-by-method summary rows, 128 hashed 8D batch arrays and 2,097,152 direct paths. |
| Page/text/render/font helper, first pass | 1 | Page size, extracted text and rendered pixels matched for all 41 pages. The additional font predicate misclassified two embedded Type 3 fonts. |
| Type 3 font follow-up and retained page assertions | 0 | For both original and rebuilt documents, the two Type 3 fonts contain 41 and one nonempty CharProcs glyph streams. All remaining fonts contain embedded data. |

The 2D primary tangent-minus-unstratified difference in positive-channel miss risk is −0.078125, with 95% Newcombe interval [−0.180276, 0.015685]. The late-versus-early 8D conditional positive share is 2/9 versus 9/62. The two exact 95% marginal intervals are [0.028145, 0.600094] and [0.068589, 0.257757]. All 2,097,152 paths absorbed within the finite observation window. The saved arrays contain 441,990,583 early-arm and 496,973,718 late-arm force evaluations. The broad conditional-share intervals leave the sign of the contrast unresolved. Full per-arm ensemble costs and truncation residuals are in `d5_evidence/path_audit.log`.

## Document comparison

PyMuPDF compared dimensions, extracted text, and every RGB pixel at 108 dpi, including 20,721,096 pixels in the 19-page article, 21,811,680 in the 20-page supplement, and 610,224 across the two figures. All four comparisons had zero changed pixels. The evidence figure also reproduced byte for byte. Both manuscript PDFs and the reference figure had different file digests from the supplied versions. Per-file and per-page SHA-256 values are archived in `d5_evidence/pdf_comparison.json`. The reference figure contains a heatmap raster and vector overlays. The evidence figure uses vector graphics throughout.

The article build reported four hyperref bookmark-string warnings and four underfull horizontal boxes. The supplement reported no such warnings. Neither TeX log reported an overfull box or unresolved references. Matplotlib substituted bold (700) for semibold in the evidence figure, whose PDF bytes still matched. The first helper used `extract_font` for every PDF font, which cannot retrieve an entire font file for an embedded Type 3 glyph dictionary. The original exit 1 log and corrected resource-level check are both included.

## Audit boundary and records

This is a same-host author-side reproduction from the frozen release and saved observations. It checks numerical summaries, path outcomes, hashes, local code checks, typesetting and rendered agreement. The Monte Carlo paths and production PDE grids were not rerun. New stochastic evidence, cross-host reproducibility, complete PDF object equivalence, full scientific correctness and referee independence are outside the tested scope. Later archive envelopes can be tied to this report by the specified manifest digest.

The evidence folder contains the ten subprocess logs, both TeX logs, four operation receipts, the path audit, the visual and font reports, and the import/vector check. The custody logs and runnable auxiliary scripts are adjacent to this document. The full external build and regenerated summaries remain in `E:/Temp/erebus-d5-en_5s_f9`.
