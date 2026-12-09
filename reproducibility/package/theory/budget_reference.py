"""Add two registered comparison budgets without revising the original reference files."""
from hashlib import sha256
from pathlib import Path
from strip_reference import Profile, dump_csv, rows_for


def main():
    here = Path(__file__).resolve().parent
    rows = []
    coarse = Profile(.125,.25,0,96,32,64)
    fine = Profile(.125,.25,0,192)
    _, rows, _ = rows_for(fine, (35,70), .25, 192)
    for item in rows:
        n=item["N"]
        item["rv_w_order_shift"] = abs(item["rv_w"] - coarse.stats(n)[0][1])
        item["rv_joint_order_shift"] = abs(item["rv_joint"] - coarse.stats(n)[1][1])
        item["Np_at_25pct"],item["Nw_at_25pct"] = 35,70
        assert fine.stats(n)[0][0] <= item["rv_w"] <= fine.stats(n)[0][2]
        assert fine.stats(n)[1][0] <= item["rv_joint"] <= fine.stats(n)[1][2]
    assert rows[0]["rv_p"] <= .25**2 < rows[0]["rv_w_lo"]
    assert rows[1]["rv_w_hi"] <= .25**2 < fine.stats(69)[0][0]
    dump_csv(here/"budget_predictions.csv", rows)
    print("budget endpoint comparisons passed")
    for item in rows:
        print(item)
    print("csv sha256", sha256((here/"budget_predictions.csv").read_bytes()).hexdigest())


if __name__=="__main__":
    main()
