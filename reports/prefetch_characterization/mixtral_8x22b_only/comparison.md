# Prefetch characterization comparison

schema: `prefetch_model_card_v1`

| model | L | k | E | R(1) full | ΔR full | slope pp/L | half-life | a*(0.6) | a*_norm | R(1) common | slope common |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixtral_8x22b_instruct_v0_1 | 56 | 2 | 8 | 0.848 | 0.532 | -0.77 | 9.2 | 11 | 0.200 | 0.786 | -0.50 |

Notes:
- `ahead_norm = ahead / (n_moe_layers - 1)`.
- Prefer common-support columns when comparing decay slopes across models.
- Half-life is an extrapolative fit parameter, not an achievable horizon.
