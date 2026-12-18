# Data snapshot used for the current results

The `data/` directory is not tracked. These checksums record which DVF files produced the
results; after downloading them again, compare the SHA-256: if it differs, the upstream
snapshot has changed and the results may not reproduce exactly.

| Year | Role | Local file | Size (bytes) | SHA-256 | Bordeaux rows | Cleaned sales |
|---|---|---|---:|---|---:|---:|
| 2024 | development (cross-validation, training) | `data/raw/33_2024.csv` | 14,423,180 | `4f30de6dee4f8149b440e4d228d12f178d9b463d273daa0257f51f99430fe45a` | 11,680 | 3,723 |
| 2025 | final test, used once | `data/raw/33_2025.csv` | 19,634,949 | `982125fc7eccfa7e1da6a548b6f2c6e4d6cdc70e38c116e152755a336c917782` | 15,456 | 4,524 |

Source: `https://files.data.gouv.fr/geo-dvf/latest/csv/<year>/departements/33.csv.gz`
(downloaded by `src/preprocessing.py`; the 2025 file was retrieved on 16 December 2026).
