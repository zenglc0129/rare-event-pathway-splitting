# Reproduce the finite-population pathway study

Start in the extracted package root, the directory containing `FINAL_STATUS.md`. Commands below use Python 3.12 in a writable copy. The recorded numerical platform is Windows x64 with IEEE binary64 arithmetic and one numerical thread per process. Install the versions listed in `reproducibility/environment/requirements.txt`. The isolated offline environment used for this audit was assembled from local installed distributions, verified against their package RECORD digests. [Environment receipt](../master/clean_environment.json)

## Registered core study and matched-work comparison

The `package` directory contains the original seed registration and complete observations for 26,624 ideal and 13,824 endpoint-monitored ensembles. Its README gives the quick replay (one ensemble per cell), optional complete replay, independent first-passage and discrete-chain reference solves, and the separate simulation and verification of 540 direct ensembles. The historical Model 2 and Model 3 production records have documented cross-seed buffer dependence. Their archived counts require the scope stated in the provenance register. [Core replay commands](package/README.md) · [Dataset provenance](../provenance/dataset_provenance.csv)

## Separately registered rare strip extension

The new `rare_regime` directory contains the preregistration, existing sampler fingerprint, eight physical cells, 6,144 raw run rows, quadrature bounds, budgets, full uncertainty summaries and timings. Both first-crossing labels use the same physical paths. The standalone replay below uses a new output directory and the frozen input files. It compares all scientific run fields and the entire 48-row statistical summary with their archived values. Process working-set and wall-time measurements are machine dependent.

```powershell
python -B reproducibility/replay_extension.py --output replay_new_strip
```

For a fresh reference integration and an independent reconstruction of the budget brackets, see the scientific extension's recorded commands and numerical checks. [Rare-strip methods and commands](../rare_regime/analysis_log.md) · [Predictions and integer brackets](../rare_regime/budget_table.csv)

## Figures, sources and audit

Rebuild all six main figures and all three supplementary figures in a new output folder from the extracted archive root.

```powershell
python -B artwork/scripts/make_figures.py --root . --output regenerated_artwork
```

The `artwork` directory is the entry for the figures in this revision. The earlier `publication_artwork` directory supplies the sealed original drawing code and compact numerical input for the figures carried forward. The main article and supplement are edited in `manuscript` and converted by the supplied Word builder. The released PDFs were rendered from the corresponding released Word bytes. [Figure manifest](../artwork/figure_manifest.csv) · [Author package index](../submission_index.md)

The package is supplied locally for author review. The authors control external distribution, licensing and any future repository deposit.
