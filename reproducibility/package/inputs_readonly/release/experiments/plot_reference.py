"""Rebuild the two field maps and finite-population illustration in Figure 1."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "data/processed/model2_reference_pde.npz") as f:
        x, y = f["x_801"], f["y_801"]
        q = f["D0p060_d0p200_801_q_star"]
        pp = f["D0p060_d0p200_801_p_plus"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained")
    for axis, values, xs, title, cmap, limits in [
        (axes[0], np.log10(np.maximum(q, 1e-8)), x, "(a)  Log success probability", "viridis", (-8, 0)),
        (axes[1], np.divide(pp, q[:len(pp)], out=np.full_like(pp,np.nan), where=q[:len(pp)]>1e-12),
         x[:len(pp)], "(b)  Positive-channel share", "cividis", (0, 1))]:
        im = axis.pcolormesh(xs[::3], y[::3], values[::3,::3].T, cmap=cmap,
                            vmin=limits[0], vmax=limits[1], rasterized=True, shading="auto")
        axis.plot(-.55,-.2,marker="o",ms=4,mec="black",mfc="white")
        axis.set(xlabel="Longitudinal position x",ylabel="Transverse position y",title=title)
        fig.colorbar(im, ax=axis, orientation="horizontal", shrink=.9, pad=.09)
    n = np.arange(2,401)
    for depth,color in [(0,"#465563"), (2,"#168579"), (8,"#b8502e")]:
        variance = (1-.03)/.03 * (1-(1-1/n)*np.exp(-2*depth/(n-1)))
        axes[2].loglog(n,np.sqrt(variance),label=f"Depth {depth}",color=color)
    axes[2].set(xlabel="Population N", ylabel="Relative standard deviation",title="(c)  Sharp channel decision")
    axes[2].legend(frameon=False,fontsize=8)
    for axis in axes:
        axis.title.set_fontsize(10)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_fontsize(9)
        axis.yaxis.label.set_fontsize(9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
