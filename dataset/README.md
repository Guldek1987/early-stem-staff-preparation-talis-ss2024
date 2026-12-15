# Dataset

The analysis uses the public-use files of the OECD TALIS Starting Strong 2024 survey. The files are not redistributed in this repository.

## Files

| File | Content | Placed in |
|---|---|---|
| `SSGINTS2.csv` | Staff questionnaire, all systems and populations (20,852 rows) | `data/raw/` |
| `SLGINTS2.csv` | Leader questionnaire (4,055 rows) | `data/raw/` |
| `TALIS_Starting_Strong2024_PUF.xlsx` | Codebook with variable labels and value codes | `data/raw/codebook/` |

Download and verify:

```bash
python scripts/download_data.py
```

The script downloads the three zip archives from `https://webfs.oecd.org/talis/2024/3S/`, extracts them and checks the SHA-256 of every file against `dataset_manifest.csv`. The files can also be downloaded manually from the OECD TALIS Starting Strong data page listed in `data_sources.json`.

## Descriptors

| File | Content |
|---|---|
| `dataset_manifest.csv` | Source URL, size in bytes, SHA-256 and retrieval time for every archive and extracted file |
| `data_sources.json` | OECD landing page, file index, report and terms of use |
| `variable_map.csv` | Every variable used: role, construct, questionnaire, code, codebook label, valid values, missing codes and analytic coding |

## Sample definition

- Population: `IDPOP = 2` (ISCED 02). Under-3 staff and the two systems that surveyed only that population are excluded.
- Result: 16,120 staff, 3,059 settings (`IDSETTING`), 14 systems (`CNTRY`); 3,048 ISCED 02 leaders merged by setting.
- Main analysis: systems with `ADJRT24 ≥ 1` (11 systems, 14,243 staff). Germany, Ireland and Norway (`ADJRT24 = 0`, insufficient) are reported separately.
- Weights: `STAFFWGT` with replicates `SRWGT1`-`SRWGT92`; `LEADERWGT` with `LRWGT1`-`LRWGT92`. Fay BRR, k = 0.5.

## Terms of use

The data are published by the OECD. Cite the OECD as the data source and follow the terms listed in `data_sources.json`.
