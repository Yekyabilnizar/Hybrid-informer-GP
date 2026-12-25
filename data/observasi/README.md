# Observed hourly sea level, Tanjung Priok 2025

* `Observasi_TanjungPriok_IOC_koli_2025_perjam.xlsx`: hourly sea level, 2025-01-01 00:00 to 2025-12-31 23:00 UTC.
  Sheets: `Hour` (data), `Keterangan` (source and citation), `QC`.
* `raw_ioc_koli/`: raw 1-minute data (gzip-compressed JSON), as returned by the IOC Sea Level Station Monitoring
  Facility web service for station `koli` (Kolinamil, Jakarta Port; operator BIG).
* Rebuild: `python src/obs_ioc_koli.py data/observasi/raw_ioc_koli OUT.xlsx` (gives an identical file).

The data are raw real-time data without official quality control. Levels are relative to the sensor reference
(no datum conversion). 13.8 % of the hours are missing and are left empty.
Cite: Flanders Marine Institute (VLIZ); Intergovernmental Oceanographic Commission (IOC) (2025).
Sea level station monitoring facility. doi:10.14284/482
