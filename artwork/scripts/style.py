"""Print style for the 190 mm source artwork and narrower Word insertions."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib import _mathtext

WIDTH = 190 / 25.4
FONT = 8.75  # 7.14 pt when a 190 mm plate is inserted at 6.10 inches
BLUE, RED, INK, GREY = "#0072B2", "#D55E00", "#111111", "#6E6E6E"
SECTIONS = {"early": (BLUE,"o","-"),"middle": (RED,"s","--"),"late": (INK,"^","-.")}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def appearance():
    # Select one metrically compatible family and make math labels match it.
    family = None
    for name in ("Liberation Sans","Arial","Helvetica"):
        try:
            font_manager.findfont(name,fallback_to_default=False)
        except ValueError:
            continue
        family=name
        break
    if family is None:
        raise RuntimeError("Install the freely available Liberation Sans font or Arial before rendering.")
    # Matplotlib has no public rcParam for script scale. At the specified Word
    # width this value gives superscripts and subscripts 6.06 pt (8.75 × .85 × 6.10 / WIDTH).
    _mathtext.SHRINK_FACTOR=.85
    plt.rcParams.update({
        "font.family":family,"font.size":FONT,"axes.labelsize":FONT,"axes.titlesize":9.75,
        "xtick.labelsize":FONT,"ytick.labelsize":FONT,"legend.fontsize":FONT,
        "font.weight":"normal","pdf.fonttype":42,"ps.fonttype":42,
        "mathtext.fontset":"custom","mathtext.rm":family,"mathtext.it":family+":italic",
        "mathtext.bf":family+":bold","mathtext.cal":family+":italic",
        "mathtext.sf":family,"mathtext.tt":family,"mathtext.fallback":"stix",
        "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.linewidth":.65,"axes.spines.top":True,"axes.spines.right":True,
        "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
        "xtick.major.size":3,"ytick.major.size":3,"xtick.major.width":.6,"ytick.major.width":.6,
        "xtick.minor.size":1.8,"ytick.minor.size":1.8,
        "xtick.major.pad":3.5,"ytick.major.pad":3.5,"axes.labelpad":3.5,"axes.grid":False,
        "legend.frameon":False,"lines.linewidth":1.1,"lines.solid_capstyle":"round",
        "savefig.facecolor":"white","axes.unicode_minus":True,"svg.hashsalt":"erebus-author-numerical"})
    return family


def panel(ax,letter):
    ax.set_title("("+letter+")",loc="left",fontweight="bold",pad=7)
