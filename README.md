# PROJECT EREBUS reproducibility archive

The current manuscript's six main figures and three supplementary figures are in [artwork](artwork/README.md). Each plate is supplied as PDF, PNG and TIFF, with its plotting code, inputs and hashes. The numerical records include every registered cell and both pointwise intervals below unity in the late 3% channel.

Clone with Git LFS installed and run `git lfs pull` to retrieve the historical grid array. Use Python 3.12. See [numerical dependencies](reproducibility/environment/requirements.txt) and the [figure rendering environment](artwork/README.md).

From the repository root:

```sh
python -B artwork/make_figures.py --output regenerated_artwork
python -B reproducibility/package/work/replay_science.py --cache replay_cache
python -B reproducibility/replay_extension.py --output replay_new_strip
```

The quick science replay samples one registered ensemble from each of 44 design cells. Add `--all` to replay all 40,448 core observations. See the [core experiments and matched-work comparison](reproducibility/package/README.md), [rare-strip experiment](rare_regime/analysis_log.md), and [historical data provenance](provenance/dataset_provenance.csv). Files within historical releases describe those versions. The distribution omits manuscript drafts and submission correspondence.
