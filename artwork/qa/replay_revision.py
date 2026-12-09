"""Redraw the installed plates and a clean relocated copy, then compare their bytes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def files(directory):
    return {p.name:sha(p) for p in sorted(directory.iterdir()) if p.is_file()}


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--renderer",type=Path,default=Path(sys.executable))
    cli.add_argument("--expect-changed",nargs="*",default=[])
    args=cli.parse_args()
    renderer=args.renderer.resolve()
    root=Path(__file__).resolve().parents[1]
    figures=root/"figures"
    previous=files(figures)
    old_manifest=json.loads((figures/"figure_manifest.json").read_text(encoding="utf-8"))
    started=now()
    with TemporaryDirectory(dir=root,prefix=".replay-") as tmp:
        scratch=Path(tmp)
        relocated=scratch/"isolated source"
        relocated.mkdir()
        for folder in ("scripts","inputs"):
            shutil.copytree(root/folder,relocated/folder)
        for name in ("make_figures.py","input_sources.json"):
            shutil.copyfile(root/name,relocated/name)
        def build(args):
            tree,dst,name=args
            temp=scratch/name
            temp.mkdir()
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",MPLCONFIGDIR=str(temp/"fonts"),
                     TMP=str(temp),TEMP=str(temp),TMPDIR=str(temp))
            command=[str(renderer),"-B",str(tree/"make_figures.py"),"--output",str(dst)]
            begin=now()
            run=subprocess.run(command,check=True,cwd=temp,env=env,capture_output=True,text=True)
            return dict(stage=name,started_utc=begin,completed_utc=now(),exit_code=run.returncode)
        with ThreadPoolExecutor(max_workers=2) as pool:
            stages=list(pool.map(build,[(root,figures,"installed"),(relocated,scratch/"rebuilt","relocated")]))
        current=files(figures)
        assert len(current)==28 and current==files(scratch/"rebuilt")
        names=[n for n in current if n!="figure_manifest.json" and current[n]!=previous[n]]
        assert {Path(n).stem for n in names}==set(args.expect_changed),names
        assert len(names)==3*len(args.expect_changed),names
        manifest=json.loads((figures/"figure_manifest.json").read_text(encoding="utf-8"))
        assert all(r["inputs"]==old_manifest["figures"][key]["inputs"] for key,r in manifest["figures"].items())
        check_env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",
                       TMP=str(scratch),TEMP=str(scratch),TMPDIR=str(scratch))
        subprocess.run([sys.executable,"-B",str(root/"qa/check_print.py"),"--figures",str(figures),
                        "--output",str(root/"qa")],cwd=scratch,env=check_env,check=True)
        measured=json.loads((root/"qa/print_check.json").read_text())
        with (root/"figure_map.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["document","number","stem","pdf","word_png","tiff","source_width_mm",
                             "source_height_mm","word_width_in","word_height_in","png_sha256"])
            for k,r in manifest["figures"].items():
                writer.writerow(["Supplementary Material" if "S" in k else "Manuscript",k[3:],k,
                    *["figures/"+k+"."+ext for ext in ("pdf","png","tif")],r["width_mm"],r["height_mm"],
                    r["word_width_in"],measured[k]["word_height_in"],r["outputs_sha256"]["png"]])
        report=dict(started_utc=started,completed_utc=now(),exit_code=0,stages=stages,copied_inputs_and_scripts_only=True,
                    count_pdf_png_tiff=27,manifest_byte_identical=True,source_input_hashes_unchanged=True,
                    prior_manifest=previous["figure_manifest.json"],changed_graphics=names,
                    other_graphics_byte_identical_to_prior=27-len(names),sha256=current)
        (root/"qa/relocated_check.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print("Changed",names,"; 27 plates and the manifest agree in both builds.")


if __name__=="__main__":
    main()
