"""Run the original independent state-matrix audit in an empty temporary directory."""
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    script=Path(tmp)/"core_audit.py"
    shutil.copy2(root/"theory/core_audit.py",script)
    subprocess.run([sys.executable,"-B",str(script)],check=True)
    def read(path):
        with path.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    assert read(Path(tmp)/"T03_table_s1.csv")==read(root/"theory/T03_table_s1.csv")
    print("Archived state-matrix table is unchanged and replays exactly.")
