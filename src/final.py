"""Stage 2: refit on train+validation with 10 seeds and evaluate once on the test set.

The configuration of each model is read from results/<dataset>/tune.jsonl (lowest validation RMSE within the grid of src/dataset.py).
Ablation models (Informer + Gaussian head, deterministic Informer) use the InformerGP
configuration, with only the GP component (and the Gaussian head) removed.

usage: python src/final.py DATA.xlsx results/obs/tune.jsonl results/obs/final KIND SEED
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *

path, tune_file, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
kinds = sys.argv[4].split(",") if len(sys.argv) > 4 else ["InformerGP", "Informer-G", "Informer", "LSTM"]
SEEDS = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
os.makedirs(outdir, exist_ok=True)
est, sc, z = load(path)

rows = [json.loads(l) for l in open(tune_file)]
best = {}
for k in ("InformerGP", "LSTM"):
    cand = [r for r in rows if r["kind"] == k and allowed(r)]
    if cand:
        best[k] = min(cand, key=lambda r: r["val"]["RMSE"])
for k in ("Informer-G", "Informer", "InformerGP-fixp"):
    best[k] = best["InformerGP"]
json.dump(best, open(f"{outdir}/selected_configs.json.{os.getpid()}", "w"), indent=1)
os.replace(f"{outdir}/selected_configs.json.{os.getpid()}", f"{outdir}/selected_configs.json")
ARCH = {"LSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
ARCH_INF = dict(d_model=64, n_heads=2, e_layers=4)

for kind in kinds:
    b = best[kind]
    D = build_data(z, b["L"], b["time"], b["target"])
    cfg = dict(ARCH.get(kind, ARCH_INF), lr=b["lr"], patience=10, beta=b.get("beta") or 0.0)
    seeds = range(41, 46) if kind.startswith("InformerGP-") else range(41, 51)
    if SEEDS:
        seeds = [v for v in seeds if v in SEEDS]
    for seed in seeds:
        f = f"{outdir}/{kind}_seed{seed}.npz"
        if os.path.exists(f):
            continue
        t = time.time()
        ck = f"{outdir}/ckpt/{kind}_seed{seed}"
        m, hist = fit(kind, cfg, D, seed, b["best_epoch"], use_val=False, ckpt=ck)
        json.dump({k: [float(v) for v in vals] for k, vals in hist.items()},
                  open(f"{outdir}/{kind}_seed{seed}_hist.json", "w"))
        mu, var, y = predict(kind, m, D, "test")
        s, c = sc.scale_[0], sc.mean_[0]
        np.savez(f, mu=mu * s + c, sd=(np.sqrt(var) * s if var is not None else np.zeros(0)),
                 y=y * s + c, starts=D["test"][4])
        rec = dict(kind=kind, seed=seed, **metrics(y, mu, var, sc), secs=round(time.time() - t))
        if kind.startswith("InformerGP"):
            rec["kernel"] = {k: float(v) for k, v in m.gp_prior.kernel_params().items()}
        print(json.dumps(rec), flush=True)
        open(f"{outdir}/runs.jsonl", "a").write(json.dumps(rec) + "\n")
        import shutil; shutil.rmtree(ck, ignore_errors=True)
