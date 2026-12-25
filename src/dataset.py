"""Dataset configuration (observed sea level, IOC koli; IGP_DATASET=obs).

  IGP_DATASET=obs (default): data/observasi/Observasi_TanjungPriok_IOC_koli_2025_perjam.xlsx, observed sea level
                             (IOC SLSMF station koli, radar), 8,760 hours 2025-01-01 00:00 to 2025-12-31 23:00 UTC,
                             with gaps (NaN); split 65/15/20 % by target hour = 5694/1314/1752 hours
                             (pre-registered in docs/protocol_obs.md before any model was trained on this file).
"""
import os

DATASET = os.environ.get("IGP_DATASET", "obs")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMN = "EST"
if DATASET == "obs":
    PATH = os.path.join(_ROOT, "data", "observasi", "Observasi_TanjungPriok_IOC_koli_2025_perjam.xlsx")
    COLUMN = "SeaLevel_obs_m"
    TRAIN_N, VAL_N, TEST_N = 5694, 1314, 1752
    START_WIB = "2025-01-01 07:00"
    BATCH = 128
else:
    raise ValueError(f"unknown IGP_DATASET={DATASET}")
GRID_TIME, GRID_TARGET = (["none"], ["raw"]) if DATASET == "obs" else (["none", "tide"], ["raw", "sdiff"])
GRID_LR = [1e-4] if DATASET == "obs" else [1e-4, 1e-3]
allowed = lambda r: r.get("time", "none") in GRID_TIME and r.get("target", "raw") in GRID_TARGET and r.get("lr", 1e-4) in GRID_LR
T1, T2, T3 = TRAIN_N, TRAIN_N + VAL_N, TRAIN_N + VAL_N + TEST_N
