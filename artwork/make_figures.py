"""Rebuild EREBUS figures from data. Run with Python >=3.11, NumPy, Matplotlib and Pillow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["MPLBACKEND"]="Agg"
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"scripts"))

import matplotlib.pyplot as plt
import matplotlib
from matplotlib.collections import QuadMesh
import numpy as np
from PIL import Image
from style import appearance, WIDTH
from workflow import make_workflow
from plot_numeric import main_prediction,budget_grid,matched_work,field_reference,controls
from new_figures import rare_regime,root_resolution,reference_sensitivity


DATA={
    "Fig1":("profiles.csv","decisions.csv"),
    "Fig2":("profiles.csv","estimators.csv"),
    "Fig3":("estimators.csv","decisions.csv","discrete_reference.csv"),
    "Fig4":("reference_profiles.csv","figure_variance.csv","figure_budget.csv"),
    "Fig5":("cost_rmse.csv","costs.csv"),
    "Fig6":(),
    "FigS1":("reference_fields.npz",),
    "FigS2":("levels.csv","arm_summary.json","e2_8d_summary.json"),
    "FigS3":("budget_table.csv","reference_checks.csv")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def audit_three(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    a,b,_=fig.axes
    tick_boxes=[t.get_window_extent(renderer) for t in b.get_yticklabels() if t.get_visible()]
    label=b.yaxis.label.get_window_extent(renderer)
    between_ticks=min(bb.x0 for bb in tick_boxes)-label.x1
    between_panels=label.x0-a.get_window_extent(renderer).x1
    pts=72/fig.dpi
    assert between_ticks*pts>=4 and between_panels*pts>=4
    estimator_labels=[t.get_text().splitlines() for t in a.get_xticklabels()]
    assert estimator_labels==[[r'$\hat{p}$',r'$N=35$'],[r'$\hat{w}$',r'$N=70$']]
    assert b.get_ylabel()==r'Mean estimated $\hat{p}$'
    assert sum(t.get_text()==b.get_ylabel() for t in fig.findobj(matplotlib.text.Text))==1
    assert all(t.get_text()!="Me" for t in fig.findobj(matplotlib.text.Text))
    return dict(gap_to_y_tick_labels_pt=round(between_ticks*pts,2),
                gap_to_panel_a_spine_pt=round(between_panels*pts,2),
                y_label_count=1,stray_Me_count=0)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,default=BASE/"inputs")
    cli.add_argument("--output",type=Path,default=BASE/"figures")
    cli.add_argument("--formats",nargs="+",choices=("pdf","png","tif"),default=["pdf","png","tif"])
    cli.add_argument("--only",nargs="+",choices=list(DATA),default=list(DATA))
    a=cli.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    plt.ioff()
    family=appearance()
    input_hashes=json.loads((BASE/"input_sources.json").read_text(encoding="utf-8"))
    paths={name:a.input/name for name in input_hashes}
    for name in {n for key in a.only for n in DATA[key]}:
        assert digest(paths[name])==input_hashes[name]["sha256"], name
    methods={"Fig1":lambda:make_workflow(a.input),"Fig2":lambda:main_prediction(paths),
             "Fig3":lambda:budget_grid(paths),"Fig4":lambda:rare_regime(a.input),
             "Fig5":lambda:matched_work(paths),"Fig6":root_resolution,
             "FigS1":lambda:field_reference(paths),"FigS2":lambda:controls(paths),
             "FigS3":lambda:reference_sensitivity(a.input)}
    receipts={}
    for key in a.only:
        figure=methods[key]()
        w,h=figure.get_size_inches()
        assert abs(w-WIDTH)<1e-12
        outputs={}
        entry=dict(width_mm=round(w*25.4,3),height_mm=round(h*25.4,3),
                   word_width_in=6.65 if key=="Fig1" else 6.10,
                   inputs={n:input_hashes[n]["sha256"] for n in DATA[key]})
        if key=="Fig3":
            entry["panel_b_spacing"]=audit_three(figure)
        for ext in a.formats:
            path=a.output/f"{key}.{ext}"
            if ext=="pdf":
                # Adjacent vector tiles can show spurious viewer hairlines at low zoom.
                # Overlap only the two PDF colour strips by stroking in the tile colour.
                strips = figure.findobj(QuadMesh) if key=="FigS1" else []
                for strip in strips:
                    strip.set_edgecolor("face")
                figure.savefig(path,format="pdf",dpi=600,metadata={"CreationDate":None,"ModDate":None})
                for strip in strips:
                    strip.set_edgecolor("none")
            else:
                dpi=600 if ext=="png" else 500 if key=="FigS1" else 1000
                # Save as RGB rather than allocating a translucent alpha channel for print.
                from io import BytesIO
                buffer=BytesIO()
                figure.savefig(buffer,format="png",dpi=dpi,facecolor="white")
                buffer.seek(0)
                with Image.open(buffer) as source:
                    rgb=source.convert("RGB")
                    if ext=="png":
                        rgb.save(path,format="PNG",dpi=(dpi,dpi),compress_level=6)
                    else:
                        rgb.save(path,format="TIFF",compression="tiff_lzw",dpi=(dpi,dpi))
                    rgb.close()
                buffer.close()
            outputs[ext]=digest(path)
        entry["outputs_sha256"]=outputs
        receipts[key]=entry
        plt.close(figure)
        print(key,outputs,flush=True)
    report=dict(matplotlib=matplotlib.__version__,numpy=np.__version__,font_family=family,
                scripts_sha256={p.name:digest(p) for p in [Path(__file__),*sorted((BASE/"scripts").glob("*.py"))]},
                figures=receipts)
    (a.output/"figure_manifest.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
