"""Reconstruct the exploratory timing kernel and check original measurements by seed.

The registration added a second channel readout and split the two grid noise
streams after T01. This replay adapter restores the original draw sequence.
"""
import csv
import importlib.util
from pathlib import Path
import numpy as np

area=Path(__file__).resolve().parent
root=area.parents[1]
source=(root/"work/diffusion.py").read_text(encoding="utf-8")
source=source.replace("step,lon,lat)","step,lon,lon)")
source=source.replace("np.random.SeedSequence(seed).spawn(3)","np.random.SeedSequence(seed).spawn(3)")
snapshot=area/"diffusion_t01_replay.py"
snapshot.write_text(source,encoding="utf-8")
spec=importlib.util.spec_from_file_location("diffusion_t01_replay",snapshot)
engine=importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
rows=list(csv.DictReader((area/"timings.csv").open()))
for r in rows:
    out=engine.simulate(r["layer"],int(r["n"]),.125,.5,0.,float(r["dt"]),int(r["seed"]))
    previous=[float(r[col]) for col in ("p","w","kills","steps_or_draws","tie_rounds","extinct")]
    assert np.array_equal(out[:6],previous,equal_nan=True),(r["seed"],out,previous)
print(f"All {len(rows)} timing rows reproduce their six scientific outputs; measured elapsed times are historical.")
