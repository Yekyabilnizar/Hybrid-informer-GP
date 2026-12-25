"""Build an hourly observed sea-level series for Tanjung Priok (Jakarta Port), 2025, from the
IOC Sea Level Station Monitoring Facility, station 'koli' (Kolinamil, Jakarta Port; operator BIG).

usage: python src/obs_ioc_koli.py data/observasi/raw_ioc_koli OUT.xlsx
RAW_DIR holds the JSON files returned by
  https://www.ioc-sealevelmonitoring.org/service.php?query=data&code=koli&timestart=...&timestop=...&format=json
IOC data are raw real-time data without quality control; the light QC below is ours:
  1. drop the 'bat' (battery) channel and the 'pr2' channel (flat, no tidal signal);
  2. remove spikes: |x - rolling 61-min median| > 0.15 m;
  3. remove flat lines: >= 30 identical consecutive minutes;
  4. hourly mean over [HH:00, HH:59] UTC  when >= 30 valid minutes, else missing.
Levels are relative to the sensor's own reference (no datum conversion)."""
import sys, glob, json, gzip
import numpy as np, pandas as pd

raw, out = sys.argv[1:3]
rows = []
for f in sorted(glob.glob(f"{raw}/koli_2025-*.json*")):
    rows += json.load(gzip.open(f, "rt") if f.endswith(".gz") else open(f))
df = pd.DataFrame(rows)
df["t"] = pd.to_datetime(df.stime)
df = df[df.sensor.isin(["rad", "prs"])].drop_duplicates(["t", "sensor"])
idx_min = pd.date_range("2025-01-01 00:00", "2025-12-31 23:59", freq="min")
hours = pd.date_range("2025-01-01 00:00", "2025-12-31 23:00", freq="h")
H = pd.DataFrame(index=hours)
qc = {}
for s in ["rad", "prs"]:
    x = df[df.sensor == s].set_index("t").slevel.sort_index()
    x = x[(x.index >= idx_min[0]) & (x.index <= idx_min[-1])].reindex(idx_min)
    n_raw = int(x.notna().sum())
    med = x.rolling(61, center=True, min_periods=15).median()
    spike = (x - med).abs() > 0.15
    run = x.diff().eq(0).astype(int)
    grp = (run == 0).cumsum()
    flat = run.groupby(grp).transform("sum") >= 29
    x = x.mask(spike | flat)
    g = x.groupby(x.index.floor("h"))
    h, n = g.mean(), g.count()
    H[f"{s}_m"] = h.where(n >= 30).reindex(hours)
    H[f"{s}_n"] = n.reindex(hours).fillna(0).astype(int)
    qc[s] = dict(minutes_raw=n_raw, spikes=int(spike.sum()), flat=int(flat.sum()),
                 hours_valid=int(H[f"{s}_m"].notna().sum()))
H.index.name = "UTC"
H.insert(0, "WIB", H.index + pd.Timedelta(hours=7))
H.insert(1, "SeaLevel_obs_m", H["rad_m"])
print(json.dumps(qc, indent=1))
mon = H["SeaLevel_obs_m"].groupby(H.index.month).agg(lambda v: v.notna().mean()).round(3)
print("radar coverage by month:", mon.to_dict())
info = pd.DataFrame({"Keterangan": [
    "Observasi tinggi muka laut per jam, Tanjung Priok (Kolinamil, Jakarta Port), 2025.",
    "Sumber: IOC Sea Level Station Monitoring Facility (VLIZ/IOC-UNESCO), stasiun 'koli', operator BIG.",
    "URL: https://www.ioc-sealevelmonitoring.org/station.php?code=koli",
    "Data mentah real-time tanpa kontrol kualitas resmi; QC ringan oleh skrip src/obs_ioc_koli.py.",
    "Kolom SeaLevel_obs_m = sensor radar (rad); prs_m = sensor tekanan (pembanding).",
    "Rata-rata jam [HH:00, HH:59] UTC; dibutuhkan >= 30 menit valid, selain itu kosong (tidak diisi).",
    "Elevasi relatif terhadap referensi sensor (bukan MSL/LAT); tidak ada konversi datum.",
    "Sitasi: Flanders Marine Institute (VLIZ); IOC (2025). Sea level station monitoring facility. doi:10.14284/482",
]})
with pd.ExcelWriter(out) as w:
    H.reset_index().to_excel(w, sheet_name="Hour", index=False)
    info.to_excel(w, sheet_name="Keterangan", index=False)
    pd.DataFrame(qc).T.to_excel(w, sheet_name="QC")
