"""Compile the two manuscripts with Tectonic and check their final citation resolution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--font-path", type=Path)
    ap.add_argument("--publish-local-pdfs", action="store_true",
                    help="copy verified PDFs to the local directory containing their TeX sources")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=False)
    for name in ["sections", "figures"]:
        shutil.copytree(root / name, build / name)
    shutil.copy2(root / "references.bib", build)
    receipt = []
    for name in ("main_jcp_revised", "supplement_jcp_revised"):
        shutil.copy2(root / (name + ".tex"), build)
        cmd = ["tectonic", "--only-cached", "--keep-logs", "--keep-intermediates"]
        if args.font_path:
            cmd += ["-Z", "search-path=" + args.font_path.resolve().as_posix()]
        cmd.append(name + ".tex")
        stamp = datetime.now(timezone.utc).isoformat()
        start = monotonic()
        with (build / (name + "_build.log")).open("x", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=build, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=900).returncode
        pdf = build / (name + ".pdf")
        runlog = build / (name + ".log")
        texlog = runlog.read_text(encoding="utf-8", errors="replace") if runlog.exists() else ""
        unresolved = re.findall(r"[^\n]*(?:undefined (?:references|citations)|(?:Citation|Reference) [^\n]+ undefined)[^\n]*", texlog, flags=re.I)
        bib = build / (name + ".bbl")
        ready = code == 0 and pdf.is_file() and bib.is_file() and not unresolved
        receipt.append(dict(name=name, command=cmd, start_utc=stamp, seconds=monotonic()-start,
                            exit_code=code, unresolved=unresolved, verified=ready,
                            pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest() if pdf.is_file() else None))
        print(name, "exit", code, "verified",ready,flush=True)
    (build / "build_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    if not all(r["verified"] for r in receipt):
        raise SystemExit(1)
    if args.publish_local_pdfs:
        for result in receipt:
            filename = result["name"] + ".pdf"
            shutil.copy2(build / filename, root / filename)


if __name__ == "__main__":
    main()
