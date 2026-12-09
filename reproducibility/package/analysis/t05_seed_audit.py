"""Read historical seed fields one file at a time. Never runs a stochastic engine."""
import csv
import hashlib
import json
from pathlib import Path


def fields(value, key=""):
    if isinstance(value, dict):
        for k, child in value.items():
            yield from fields(child, k)
    elif isinstance(value, list):
        for child in value:
            yield from fields(child, key)
    elif type(value) is int and "seed" in key.lower():
        yield value


def audit(root):
    data = root / "inputs_readonly/release"
    source = root / 'historical_original/data/raw'
    seen = set()
    receipt = {}
    for label, directory in (("original", source), ("archived", data/"data/raw")):
        paths = sorted(directory.rglob("*.json")); seeds = set(); digests = hashlib.sha256()
        for p in paths:
            raw = p.read_bytes()
            digests.update((p.relative_to(directory).as_posix() + ' ' + hashlib.sha256(raw).hexdigest() + '\n').encode())
            seeds.update(fields(json.loads(raw.decode("utf-8-sig"))))
        seen.update(seeds)
        receipt[label] = {"n_json":len(paths), "n_seed_ids":len(seeds), "input_index_sha256":digests.hexdigest()}
    reg = json.loads((data/"configs/jcp_seed_registry.json").read_text())
    assert receipt["original"]["n_seed_ids"] == reg["historical_seed_fields_distinct"]
    seen.update(range(10000,50000))
    with (data/"configs/e1_e3_schedule.csv").open(newline="",encoding="utf-8-sig") as stream:
        seen.update(int(row['seed']) for row in csv.DictReader(stream))
    for a,b in reg['optional_8d_reserved_blocks']:
        seen.update(range(a,b+1))
    seen.add(reg['bootstrap_seed'])
    for name,lo,hi in [('L1',58000,84623),('L2',84624,98447),('spare',98448,98999),
                       ('reference',99000,99899),('analysis',99900,99949)]:
        receipt[name] = {'min':lo, 'max':hi, 'overlap':sorted(seen.intersection(range(lo,hi+1)))}
    return receipt


if __name__ == '__main__':
    print(json.dumps(audit(Path(__file__).resolve().parents[1]), indent=2))
