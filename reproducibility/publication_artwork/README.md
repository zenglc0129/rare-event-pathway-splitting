# Publication artwork

Figure 1 is an explanatory schematic. The paths and slots are schematic. Its commitment curve is numerical and is generated from the archived quadrature for the early symmetric section at launch probability 1/8. Its test counts are the recorded decisions from the six registered tests. The numerical figures show deterministic references, point estimates and ensemble-level uncertainty. The submitted captions identify the target and interval in each case.

Run the following commands from the project root in the Python 3.12 environment specified under `reproducibility/environment`. The workflow command writes its three formats into this directory. The second command regenerates the two main and three supplementary data figures into a new directory using the verified study data.

```powershell
python -B JCP_ARTWORK_SOURCE/plotting_scripts/figure_01_workflow.py
python -B JCP_ARTWORK_SOURCE/plotting_scripts/plot_numeric.py --study-root . --output qa/numeric_replay
```

The SVGs retain editable text and vector elements. PDF versions provide print sources. The manuscript embeds the PNG previews. The mathematical expressions and captions in the Word files remain editable. Numerical input and output hashes are in `figure_metadata`. Scientific-figure sources remain outside the Word submission folder.

For a portable run, copy this artwork directory to a new location and start in its root. The two commands below use the compact inputs under `figure_metadata/plot_inputs` and the same pinned versions of NumPy and Matplotlib. The workflow checks the profile and decision-file hashes before drawing. The numerical plotting script checks the manifest for the compact bundle.

```powershell
python -B plotting_scripts/figure_01_workflow.py
python -B plotting_scripts/plot_numeric.py --inputs figure_metadata/plot_inputs --output regenerated
```
