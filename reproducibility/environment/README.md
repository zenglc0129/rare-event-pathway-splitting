# Numerical environment

Use Python 3.12 on Windows x64 for bitwise replay. The eight top-level numerical dependencies are listed in [requirements.txt](requirements.txt). The complete set of packages loaded into the clean QA environment, their installed versions and their wheel RECORD verification counts are in [the distribution ledger](../../master/clean_env_distributions.csv). The QA environment used its own site-packages directory and passed NumPy, SciPy quadrature, Numba JIT, pandas and Matplotlib import checks. [Isolation receipt](../../master/clean_environment.json)

The historical installed.txt lists the previous development host. It includes unrelated desktop packages and is not an installation recipe. The named pinned numerical dependencies suffice for the registered strip and direct-Monte-Carlo entry points. The optional historical geometry adapter also uses a CPU PyTorch installation as described in the [core replay instructions](../package/README.md).
