"""Job runner for all experiments (docs/protocol_obs.md).

Every experiment is split into small jobs (one tuning configuration, one seed, ...). Several workers can run
at the same time; each takes the next job whose dependencies are done. A job that was interrupted is taken
over by the next worker and continues from its per-epoch checkpoint.

usage: python src/run_all.py worker      # run jobs until none is left
       python src/run_all.py status      # list job states
"""
import os, sys, json, time, subprocess, itertools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.environ.get("IGP_DATASET", "obs")
assert DS == "obs"
OUT = os.environ.get("IGP_OUT") or os.path.join(ROOT, "results", DS)
JOBDIR = os.path.join(OUT, "jobs")
DATA = os.path.join(ROOT, "data", "observasi", "Observasi_TanjungPriok_IOC_koli_2025_perjam.xlsx")
PY = sys.executable
ENV = dict(os.environ, IGP_DATASET=DS, IGP_EXTRA_OUT=os.path.join(OUT, "extra"), OMP_NUM_THREADS="1",
           TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2")
TUNE, FINAL, CURVES = f"{OUT}/tune.jsonl", f"{OUT}/final", f"{OUT}/curves"
N_GRID = 16
_T, _G = (["none"], ["raw"]) if DS == "obs" else (["none", "tide"], ["raw", "sdiff"])
_LR = [1e-4] if DS == "obs" else [1e-4, 1e-3]
GRID_J = [j for j in range(N_GRID) if ["none", "tide"][(j // 4) % 2] in _T and ["raw", "sdiff"][(j // 2) % 2] in _G
          and [1e-4, 1e-3][j % 2] in _LR]
MAX_EP = "50"
SEEDS, SEEDS_K = range(41, 51), range(41, 42)
EXTRA_DEEP = ["ProbLSTM", "DeepAR", "GRU", "DLinear"]


def jobs():
    J = []
    py = lambda script, *a: [PY, os.path.join(ROOT, "src", script), *a]
    tune_of = {}
    for kind in ["InformerGP", "LSTM"]:
        tune_of[kind] = [f"tune_{kind}_{j}" for j in GRID_J]
    for j in GRID_J:
        for kind in ["InformerGP", "LSTM"]:
            J.append((f"tune_{kind}_{j}", [], py("tune.py", DATA, kind, TUNE, "0.5", MAX_EP), {"TUNE_PART": f"{j}/{N_GRID}"}))
    for seed in SEEDS:
        for kind, dep in [("InformerGP", "InformerGP"), ("LSTM", "LSTM"), ("Informer-G", "InformerGP"), ("Informer", "InformerGP")]:
            J.append((f"final_{kind}_{seed}", tune_of["InformerGP"] + tune_of["LSTM"],
                      py("final.py", DATA, TUNE, FINAL, kind, str(seed)), {}))
    for kind in ["InformerGP", "LSTM", "Informer-G", "Informer"]:
        J.append((f"curves_{kind}", [f"final_InformerGP_41", f"final_LSTM_41"],
                  py("curves.py", DATA, f"{FINAL}/selected_configs.json", CURVES, kind), {}))
    for seed in SEEDS_K:
        for kind in ["InformerGP-fixp"]:
            J.append((f"final_{kind}_{seed}", tune_of["InformerGP"] + tune_of["LSTM"],
                      py("final.py", DATA, TUNE, FINAL, kind, str(seed)), {}))
    for kind in ["InformerGP", "LSTM"]:
        for L in [24, 48, 96, 168, 336]:
            J.append((f"senslen_{kind}_{L}", tune_of[kind], py("sens_len.py", DATA, TUNE, f"{OUT}/sens_len.jsonl", kind, str(L)), {}))
    xb = lambda *a: py("extra_baselines.py", *a)
    J.append(("extra_GPR", [], xb("gpr"), {}))
    J.append(("extra_SARIMA", [], xb("sarima"), {}))
    for kind in EXTRA_DEEP:
        tj = []
        for j in GRID_J:
            if kind == "DeepAR" and (j // 2) % 2 == 1:
                continue
            tj.append(f"xtune_{kind}_{j}")
            J.append((tj[-1], [], xb("tune", kind, MAX_EP), {"TUNE_PART": f"{j}/{N_GRID}"}))
        for seed in SEEDS:
            J.append((f"xfinal_{kind}_{seed}", tj, xb("final", kind, str(seed)), {}))
    os.makedirs(f"{OUT}/analysis", exist_ok=True)
    J.append(("cost", [n for n, *_ in J],
              py("cost.py", DATA, f"{FINAL}/selected_configs.json", f"{OUT}/analysis/table_params.csv"), {}))
    return J


def state(name):
    if os.path.exists(f"{JOBDIR}/{name}.done"):
        return "done"
    lock = f"{JOBDIR}/{name}.lock"
    if os.path.exists(lock):
        try:
            return "running" if alive(int(open(lock).read())) else "stale"
        except (ValueError, FileNotFoundError):
            return "stale"
    if os.path.exists(f"{JOBDIR}/{name}.failed"):
        return "failed"
    return "todo"


def alive(pid):
    """True if process pid is running. On Windows os.kill(pid, 0) would terminate it, so ask the kernel instead."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def claim(name):
    lock = f"{JOBDIR}/{name}.lock"
    if state(name) == "stale":
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    return True


def worker():
    os.makedirs(JOBDIR, exist_ok=True)
    log = open(f"{OUT}/worker_{os.getpid()}.log", "a")
    while True:
        J = jobs()
        st = {n: state(n) for n, *_ in J}
        ready = [j for j in J if st[j[0]] in ("todo", "stale") and all(st[d] == "done" for d in j[1])]
        if not ready:
            if all(s in ("done", "failed") for s in st.values()):
                print("all jobs finished", flush=True); return
            if "running" not in st.values():
                print("no job can start: a job it depends on has failed", flush=True); return
            time.sleep(60); continue
        name, deps, argv, env = ready[0]
        if not claim(name):
            time.sleep(1); continue
        log.write(f"{time.strftime('%F %T')} start {name}\n"); log.flush()
        r = subprocess.Popen(argv, env=dict(ENV, **env), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        open(f"{JOBDIR}/{name}.lock", "w").write(str(r.pid))
        r.wait()
        if r.returncode == 0:
            open(f"{JOBDIR}/{name}.done", "w").write(time.strftime("%F %T"))
        else:
            open(f"{JOBDIR}/{name}.failed", "w").write(str(r.returncode))
        os.remove(f"{JOBDIR}/{name}.lock")
        log.write(f"{time.strftime('%F %T')} end {name} rc={r.returncode}\n"); log.flush()


def status():
    from collections import Counter
    J = jobs()
    c = Counter(state(n) for n, *_ in J)
    print(dict(c), "of", len(J))
    for n, *_ in J:
        s = state(n)
        if s in ("running", "failed", "stale"):
            print(" ", s, n)


if __name__ == "__main__":
    {"worker": worker, "status": status}[sys.argv[1]]()
