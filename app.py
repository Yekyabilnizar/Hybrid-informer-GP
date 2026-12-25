"""Run the whole study: all experiments, then the tables, statistical tests and figures.

usage: python app.py                 run everything with one worker
       python app.py --workers 4     run up to 4 jobs at the same time (one CPU core each)
       python app.py --status        show how many jobs are done
       python app.py --analysis      only recompute tables and figures from finished results

Results are written to results/obs/ (tables and figures in results/obs/analysis/ and results/obs/figures/).
An interrupted run continues where it stopped when app.py is started again.
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
DATA = os.path.join(ROOT, "data", "observasi", "Observasi_TanjungPriok_IOC_koli_2025_perjam.xlsx")
OUT = os.path.join(ROOT, "results", "obs")
ENV = dict(os.environ, IGP_DATASET="obs", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
           IGP_EXTRA_DIR=os.path.join(OUT, "extra", "final"))


def run(script, *args):
    return subprocess.run([sys.executable, os.path.join(SRC, script), *args], env=ENV, cwd=ROOT).returncode


def check():
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is needed.")
    missing = []
    for mod in ["tensorflow", "numpy", "pandas", "openpyxl", "scipy", "sklearn", "statsmodels", "matplotlib", "tabulate"]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit("Missing packages: " + ", ".join(missing) + "\nInstall them with:  pip install -r requirements.txt")
    if not os.path.exists(DATA):
        sys.exit(f"Data file not found: {DATA}")


def experiments(workers):
    print(f"Running all experiments with {workers} worker(s); progress is logged in {OUT}{os.sep}worker_*.log",
          flush=True)
    procs = [subprocess.Popen([sys.executable, os.path.join(SRC, "run_all.py"), "worker"], env=ENV, cwd=ROOT)
             for _ in range(workers)]
    rc = [p.wait() for p in procs]
    run("run_all.py", "status")
    if any(rc):
        sys.exit("A worker stopped with an error; see the worker logs.")
    failed = [f for f in os.listdir(os.path.join(OUT, "jobs")) if f.endswith(".failed")]
    if failed:
        sys.exit("Failed jobs: " + ", ".join(f[:-7] for f in failed) + ". Delete their .failed files in "
                 f"{os.path.join(OUT, 'jobs')} and start app.py again to retry them.")


def analysis():
    print("Computing tables, statistical tests and figures", flush=True)
    if run("analysis.py", DATA, os.path.join(OUT, "final"), os.path.join(OUT, "curves"), os.path.join(OUT, "analysis")):
        sys.exit("analysis.py failed")
    if run("manuscript_figures.py", DATA, OUT, os.path.join(OUT, "figures")):
        sys.exit("manuscript_figures.py failed")
    print(f"\nDone. Tables: {os.path.join(OUT, 'analysis')}\n      Figures: {os.path.join(OUT, 'figures')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--analysis", action="store_true")
    a = ap.parse_args()
    check()
    if a.status:
        run("run_all.py", "status")
    elif a.analysis:
        analysis()
    else:
        experiments(max(1, a.workers))
        analysis()
