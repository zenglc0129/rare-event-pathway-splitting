"""T01 exploratory CPU benchmark of the copied legacy AMS and finite-difference solver."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import monotonic, perf_counter, sleep, process_time
from types import SimpleNamespace

import psutil


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "src"
sys.path.insert(0, str(SOURCE))


def save(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(encoded)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpu", type=int, required=True)
    ap.add_argument("--phase", choices=["prepare", "sample"], required=True)
    ap.add_argument("--width", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    me = psutil.Process()
    me.cpu_affinity([args.cpu])
    out = args.out
    tag = f"{args.phase}_{args.width}_{args.rank}"
    start = perf_counter()
    import numpy as np
    from erebus.models.model2_langevin2d import solve_model2_pde
    from erebus.algorithms.base import Model2Adapter
    from erebus.algorithms.ams import run_ams
    imports = perf_counter() - start

    def one_run(ref, n, seed):
        before = perf_counter()
        cpu0 = process_time()
        ad = Model2Adapter(x0=(-.55,-.20), D=.060, delta=.20, dt=.0005,
                           score_type="exact_committor", pde_sol=ref)
        after_init = perf_counter()
        res = run_ams(ad, m_init=n, k_kill=1, seed=seed, seed_tier="exploratory")
        elapsed = perf_counter()-before
        assert res.total_steps == res.total_force_evals and res.total_steps > 0
        return dict(seed=seed,n=n,wall_s=elapsed,adapter_s=after_init-before,
                    algorithm_s=res.wall_time_s,cpu_s=process_time()-cpu0,
                    force=res.total_force_evals,steps=res.total_steps,
                    ams_iterations=int(res.extra["n_ams_iters"]),p_hat=float(res.p_hat),
                    p_plus_hat=float(res.p_channels_hat[1]),
                    zero_success=bool(res.p_hat==0),miss_positive=bool(res.p_channels_hat[1]==0),
                    reached_iteration_cap=bool(res.extra["n_ams_iters"]>=50_000))

    if args.phase == "prepare":
        timings = []
        for grid in (81,161,241):
            t0 = perf_counter()
            ref = solve_model2_pde(D=.060,delta=.20,nx=grid,ny=grid,scheme="auto")
            rt = perf_counter()-t0
            timings.append(dict(grid=grid,elapsed_s=rt,scheme=ref.scheme,
                residual_linf=ref.residual_q_linf,channel_sum_error=ref.conservation_err_linf,
                p=ref.eval_point(-.55,-.20)["p"],dtype=str(ref.q_star.dtype)))
        wr0 = perf_counter()
        with (out/"pilot_reference.npz").open("xb") as f:
            np.savez(f,x=ref.x,y=ref.y,q=ref.q_star)
            f.flush()
            os.fsync(f.fileno())
        wr = perf_counter()-wr0
        # Same seed + size for a cold/warm comparison with identical paths.
        cold,hot = [one_run(ref,32,1910) for _ in range(2)]
        assert (cold["p_hat"],cold["force"]) == (hot["p_hat"],hot["force"])
        save(out/"preflight.json",dict(
            python=sys.version,executable=sys.executable,platform=platform.platform(),
            implementation=str(Path(sys.modules["erebus.algorithms.ams"].__file__).relative_to(HERE)),
            versions={k:importlib.metadata.version(k) for k in ("numpy","scipy","numba","llvmlite","torch","psutil")},
            clock=datetime.now(timezone.utc).isoformat(),fp64=True,affinity=me.cpu_affinity(),
            threads={key:os.environ.get(key) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS")},
            cpu_import_seconds=imports,reference_solves=timings,reference_write_s=wr,
            reference_bytes=(out/"pilot_reference.npz").stat().st_size,
            first_invocation=cold,repeat_invocation=hot,process_peak_working_set_bytes=me.memory_info().peak_wset))
        return

    io0 = perf_counter()
    with np.load(out/"pilot_reference.npz",allow_pickle=False) as f:
        ref = SimpleNamespace(x=f["x"],y=f["y"],q_star=f["q"])
    ref_load = perf_counter()-io0
    warm = one_run(ref,32,1911+args.rank)
    save(out/f"{tag}.ready", dict(warmup=warm,imports_s=imports,ref_load_s=ref_load,pid=os.getpid()))
    deadline = monotonic()+180
    while not (out/f"go_{args.width}").is_file():
        if monotonic()>deadline:
            raise TimeoutError("worker barrier")
        sleep(.025)
    rows = []
    cpu0 = process_time()
    t0 = perf_counter()
    for i in range(args.rank,64,args.width):
        # Alternate population by full worker blocks to balance workload across widths.
        n = 32 if (i//4)%2==0 else 96
        rows.append(one_run(ref,n,1920+i))
    group_worker_s = perf_counter()-t0
    save(out/f"{tag}.json",dict(width=args.width,rank=args.rank,affinity=me.cpu_affinity(),
        reference_read_s=ref_load,import_s=imports,warm=warm,worker_sample_s=group_worker_s,
        worker_cpu_s=process_time()-cpu0,process_peak_working_set_bytes=me.memory_info().peak_wset,
        rows=rows))


if __name__ == "__main__":
    main()
