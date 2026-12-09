"""Draw the six-panel explanatory figure. Only the curve in (b) is numerical."""
import csv
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

ART = Path(__file__).resolve().parents[1]
STUDY = ART.parent
PROFILE = STUDY / "reproducibility/package/theory/T05_verified_reference/profiles.csv"
DECISIONS = STUDY / "reproducibility/package/analysis/T11_tables/decisions.csv"
if not PROFILE.is_file() or not DECISIONS.is_file():
    PROFILE = ART / "figure_metadata/plot_inputs/profiles.csv"
    DECISIONS = ART / "figure_metadata/plot_inputs/decisions.csv"
assert sha256(PROFILE.read_bytes()).hexdigest()=="5c5597e9d0d5d97f0bb3cddd338132ba0ac5fdd9d314f56dcc76ea12b69b7d5b"
assert sha256(DECISIONS.read_bytes()).hexdigest()=="cc203ddc1b645387e349f414a340babf92ed0794e812f3752bde8e060459fefa"
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                            "pdf.fonttype": 42, "svg.hashsalt": "jcp-pathway-overview"})
INK, TEAL, OCHRE, GREY = "#172b32", "#0b655f", "#934b1c", "#65747a"
LIGHT = "#c4ccce"
fig = plt.figure(figsize=(7.32, 4.38), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 528), ylim=(316, 0))
ax.axis("off")


def txt(x, y, value, size=8.2, color=INK, bold=False, **opts):
    return ax.text(x, y, value, fontsize=size, va="center", color=color,
                   fontweight="semibold" if bold else "normal", **opts)


def line(xs, ys, color=INK, width=1.15, style="-"):
    return ax.plot(xs, ys, lw=width, color=color, ls=style, solid_capstyle="round")[0]


def arrow(x, y, x2, y2, color=TEAL, width=1.25, dashed=False):
    ax.add_patch(FancyArrowPatch((x, y), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=8.2, lw=width, color=color,
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def panel(x, y, letter, name):
    txt(x, y, "(" + letter + ")", 9.3, TEAL, True)
    txt(x + 20, y, name, 9.6, INK, True)
    line([x, x+156], [y+9, y+9], LIGHT, .75)


# (a) Two explicitly schematic successful paths. Points mark their *first*
# section contacts. The second trajectory crosses back after its first hit.
panel(4, 11, "a", "First crossing")
line([18,18], [37,95], INK, 1.8)
line([149,149], [37,95], INK, 1.8)
line([87,87], [37,66], TEAL, 1.6)
line([87,87], [66,95], OCHRE, 1.6, "--")
txt(6, 29, "Reactant A", 7.8); txt(156,29,"Product B",7.8,ha="right")
txt(87, 29, "section", 7.6, ha="center")
line([30,41,52,68,79,87,102,113,130,149], [69,63,66,54,50,47,51,40,51,54], TEAL)
line([30,46,59,69,80,87,100,81,103,124,149], [69,73,69,77,81,82,76,71,70,77,73], OCHRE,1.1,"--")
ax.plot(30,69,"o",ms=3.5,color=INK)
ax.plot(87,47,"o",ms=4,color=TEAL); ax.plot(87,82,"s",ms=4,color=OCHRE)
txt(5,109,"First hit fixes the channel label.",8.05)
txt(5,124,r"$p$: success    $w$: share given success",7.8)

# (b) The plot is the archived symmetric, early-section physical reference.
panel(185, 11, "b", "Stopped history")
with PROFILE.open(encoding="utf-8-sig", newline="") as source:
    rows = [r for r in csv.DictReader(source) if float(r["p"]) == .125 and
            float(r["f"]) == .25 and float(r["eta"]) == 0]
rows.sort(key=lambda r: float(r["s"]))
depth = np.array([float(r["s"]) for r in rows]) / np.log(8)
phi = np.array([float(r["phi"]) for r in rows])
assert len(rows) > 100 and abs(phi[0]) < 1e-12 and abs(phi[-1]-1) < 1e-12
line([202,202,329],[36,83,83],INK,.85)
line(202+125*depth,83-43*phi,TEAL,1.65)
txt(187,60,r"$\phi$",8.5);txt(196,40,"1",7.2,ha="right")
txt(200,92,"0",7.5);txt(324,92,"1",7.5)
txt(258,93,r"$s/L$",8,ha="center")
txt(186,109,r"$s=\log(\ell/p)$;  $H_s=E^*[I\mid\mathrm{prefix}]$",7.9)
txt(186,124,r"$\phi(s)=\mathrm{Var}^*(H_s)/[w(1-w)]$",7.9)

# (c) Read the upper two right-hand slots backward. Their redirection at
# the mark identifies a common parent; all three horizontal rows are slots.
panel(366,11,"c","Neutral copying")
for yy in (43,65,87):
    line([371,519],[yy,yy], LIGHT, .9)
line([372,518],[43,43],TEAL,1.7)
line([444,518],[65,65],TEAL,1.7)
arrow(444,44,444,62,TEAL)
txt(449,54,"copy",7.5,TEAL)
ax.plot(444,43,"o",color=TEAL,ms=3.3)
ax.plot(444,65,marker="s",mfc="white",mec=TEAL,ms=3.8)
arrow(508,43,491,43,INK,.8);arrow(508,65,491,65,INK,.8)
txt(371,31,"Parent",7.5);txt(371,57,"Victim",7.5)
txt(367,109,"Uniform distinct victim and parent.",8.05)
txt(367,124,"A copied prefix has a fresh future.",8.05)
arrow(163,65,178,65);arrow(344,65,359,65)

# Route the logic from (c) to (d), across the open inter-row space.
line([514,514,14],[133,147,147],TEAL,1)
arrow(14,147,14,159)
panel(4,174,"d","Finite population")
txt(5,201,"Profile → pair covariance",8.5,TEAL,True)
txt(5,221,r"Fraction variance $\mathrm{Var}(\hat w)$",8.45)
txt(5,241,r"Joint variance via rate $Nr^2$",8.45)
txt(5,261,"Invert for the RMSE budget.",8.3)
line([5,156],[272,272],LIGHT,.65)
txt(5,286,"Miss bound from neutral roots",8.15)
txt(5,301,r"$r=1-1/N$",7.8,GREY)

panel(185,174,"e","Numerical checks")
txt(186,201,"Exact strip first passage",8.5,TEAL,True)
txt(186,220,"Finite-state generator moments",8.15)
txt(186,239,"Endpoint AMS with overshoot",8.15)
line([186,337],[251,251],LIGHT,.65)
with DECISIONS.open(encoding="utf-8-sig", newline="") as source:
    decisions = list(csv.DictReader(source))
variance_count = sum(r["test"]=="variance_ratio" and r["decision"]=="equivalent" for r in decisions)
budget_count = sum(r["test"]=="budget_relative_rmse" and r["decision"]=="unresolved" for r in decisions)
assert (len(decisions),variance_count,budget_count)==(6,4,2)
txt(186,269,f"{variance_count} variance tests met equivalence.",7.9)
txt(186,288,f"{budget_count} budget tests remain unresolved.",7.9)

panel(366,174,"f","Validity limits")
txt(367,201,"Continuous strong Markov paths",8.05)
txt(367,219,"Exact committor; no overshoot",8.05)
txt(367,237,"Neutral copying; independent futures",7.75)
line([367,521],[251,251],OCHRE,1,"--")
txt(367,268,"Physical-time selection, biased",8.05,OCHRE)
txt(367,283,"copying or discrete overshoot",8.05,OCHRE)
txt(367,298,"requires a separate argument.",8.05,OCHRE)
arrow(163,229,178,229)
arrow(344,229,359,229,GREY,1,True)

for fmt in ("svg","pdf","png"):
    meta = {"Date":None} if fmt=="svg" else {"CreationDate":None,"ModDate":None} if fmt=="pdf" else {}
    fig.savefig(ART / ("figure_01_workflow."+fmt), dpi=600, metadata=meta)
(ART/"figure_metadata/figure_01_workflow.json").write_text(json.dumps({
    "kind":"Explanatory schematic with reference curve in panel b",
    "panel_b_dataset":PROFILE.relative_to(STUDY).as_posix(),
    "source_sha256":sha256(PROFILE.read_bytes()).hexdigest(),
    "selection":{"p":.125,"f":.25,"eta":0},"ordinates":len(rows),
    "schematic_panels":["a","c","d","f"],
    "panel_e":{"methods":"Types of independently checked calculation",
               "observed_decisions":DECISIONS.relative_to(STUDY).as_posix(),
               "source_sha256":sha256(DECISIONS.read_bytes()).hexdigest(),
               "variance_equivalent":variance_count,"budget_unresolved":budget_count},
    "tool":"OpenAI Codex 0.174.0-alpha.17, layout and Python drawing code",
    "plotting":"Matplotlib "+matplotlib.__version__},indent=2),encoding="utf-8")
