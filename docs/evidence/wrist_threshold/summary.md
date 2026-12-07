# Wrist threshold analysis

- videos: 18731 (without shoulders: 0)
- detected hand-frames: 1372750 | with trusted pose wrist: 1369059 (99.7%)

| percentile | distance (shoulder widths) |
|---|---|
| p50 | 0.054 |
| p90 | 0.130 |
| p95 | 0.166 |
| p99 | 0.263 |
| p99.9 | 0.654 |
| max | 5.07 |

| threshold | hand-frames removed | % of trusted | videos affected |
|---|---|---|---|
| 0.5 | 1993 | 0.146% | 607 (3.2%) |
| 0.7 | 1220 | 0.089% | 375 (2.0%) |
| 1.0 | 786 | 0.057% | 246 (1.3%) |
