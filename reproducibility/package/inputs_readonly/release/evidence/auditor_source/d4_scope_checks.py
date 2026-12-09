"""Independent scalar and frozen-output checks for the D4 author-side review."""
from fractions import Fraction as F
from math import exp, log, sqrt
from pathlib import Path
import hashlib
import json
import re


def allocation():
    pi, rj, ro = F(1, 2), F(1, 1000), F(1, 2)
    p = pi * (rj + ro)
    w = pi * rj / p
    a = ((1-w)**2 * pi*rj*(1-rj) + w*w*pi*ro*(1-ro)) / p**2
    b = ((1-w)**2 * pi*rj*rj + w*w*pi*ro*ro) / p**2
    assert a / b == 500
    ceiling = 6
    kmax = ceiling - 1
    assert kmax < sqrt(a/b)
    objectives = [float((a/k+b)*(1+k)/ceiling) for k in range(1, kmax+1)]
    assert all(right < left for left, right in zip(objectives, objectives[1:]))
    print("fixed budget: unconstrained", sqrt(a/b), "upper bound", kmax, "objectives", objectives)


def threshold():
    eff = (99+.7)**2 / (99+.7**2)
    critical = log(20)/.03
    assert critical < eff < 100 and exp(-.03*eff) < .05
    print("Kish: exact critical", critical, "99 unit weights plus 0.7", eff, "risk bound", exp(-.03*eff))


def historical_and_sources():
    base = Path(__file__).resolve().parents[1]
    release = base / "release"
    root = base / "runtime_logs/build_RC1"
    rows = json.loads((release/"data/processed/day3_model2_stat_tables.json").read_text())["prd_aggregate_by_method"]
    for name in ("AMS_q", "CGS_q", "IOWS_q", "IOWS_qtilde", "CSS_Oracle"):
        row = rows[name]
        print("historical", name, row["total_applicable"], row["total_reps"], row["total_violations"])
    for target in ("main_jcp_revised", "supplement_jcp_revised"):
        src = root / (target+".tex")
        text = src.read_text(encoding="utf8")
        for sec in re.findall(r"\\input\{([^}]+)\}", text):
            text += "\n"+(root/(sec+".tex")).read_text(encoding="utf8")
        # Nested figure/result inputs contain no citations in this candidate.
        cited = {k for group in re.findall(r"\\cite\{([^}]+)\}",text) for k in group.split(",")}
        printed = set(re.findall(r"\\bibitem\{([^}]+)\}",(root/(target+".bbl")).read_text(encoding="utf8")))
        assert cited == printed
        digest = hashlib.sha256((root/(target+".pdf")).read_bytes()).hexdigest()
        assert digest == hashlib.sha256((release/(target+".pdf")).read_bytes()).hexdigest()
        print("PDF", target, digest, "resolved citation keys",len(cited))
    inventory = base / "gates/G3-results-SHA256SUMS"
    checked = 0
    for line in inventory.read_text(encoding="utf-8-sig").splitlines():
        digest, rel = line.split(None, 1)
        rel = rel.strip().replace("\\","/")
        candidates = [base.parent/rel, base/rel, release/rel, release/"results"/rel]
        actual = next(p for p in candidates if p.is_file())
        assert hashlib.sha256(actual.read_bytes()).hexdigest() == digest.lower(), rel
        checked += 1
    print("unchanged G3 result files", checked)


if __name__ == "__main__":
    allocation()
    threshold()
    historical_and_sources()
