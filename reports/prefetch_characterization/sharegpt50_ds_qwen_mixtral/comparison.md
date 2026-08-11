# Prefetch characterization comparison

schema: `prefetch_model_card_v1`

| model | L | k | E | R(1) full | ΔR full | slope pp/L | half-life | a*(0.6) | a*_norm | R(1) common | slope common |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek_v2_lite | 26 | 6 | 64 | 0.812 | 0.516 | -1.91 | 2.9 | 5 | 0.200 | 0.770 | -1.61 |
| qwen3_30b_a3b | 48 | 8 | 128 | 0.872 | 0.632 | -1.02 | 9.8 | 13 | 0.277 | 0.819 | -0.91 |
| mixtral_8x7b_instruct_v0_1 | 32 | 2 | 8 | 0.851 | 0.507 | -1.42 | 4.4 | 8 | 0.258 | 0.812 | -1.34 |

Notes:
- `ahead_norm = ahead / (n_moe_layers - 1)`.
- Prefer common-support columns when comparing decay slopes across models.
- Half-life is an extrapolative fit parameter, not an achievable horizon.
