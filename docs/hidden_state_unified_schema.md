# Hidden State Unified Schema

This schema is used by `run_hidden_state_unified_suite.py` and is independent
from the older single-purpose scripts.

## Schema version

- `hidden_state_unified_v1`

## Output files

- `metadata.json`
- `overall_summary.json`
- `layer_distance_summary.csv`
- `gate_pair_summary.csv`
- `ahead_summary.csv`
- `target_layer_ahead_summary.csv`
- `source_layer_window_summary.csv`
- `source_target_pair_summary.csv`
- `distance_accuracy_correlation_by_ahead.csv`
- `gamma_alpha_summary.csv`
- `sample_summary.csv`
- `generated_samples.jsonl`
- `hidden_state_unified_records.jsonl` or `hidden_state_unified_records.jsonl.gz`

## Core identifiers

- `sample_id`: stable ordinal within the loaded dataset slice
- `source_index`: ordinal in the original file order
- `source_path`: absolute source file path or `<prompt>`
- `source_key`: field/file key used to build the prompt
- `sample_hash`: hash of the canonical sample payload
- `prompt_hash`: hash of the final model prompt text

## Per-sample summary

`sample_summary.csv` records:

- `kind`
- `input_tokens`
- `generated_tokens`
- `total_runtime_s`
- `avg_decode_ms`
- `layer_distance_rows`
- `gate_pair_rows`
- `gamma_eval_rows`

## Layer-distance rows

`layer_distance_summary.csv` records adjacent-layer hidden-state distance with:

- `source_layer`
- `target_layer`
- `l1_mean`
- `l2_rms`
- `relative_l2`
- `cosine_distance`

## Gate / prefetch rows

`gate_pair_summary.csv` records source-to-target prefetch comparisons with:

- `source_layer`
- `target_layer`
- `ahead`
- `recall_at_pred_top1..topN`
- `weighted_recall`
- `top1_hit`
- `exact_at_topk`
- `jaccard_at_topk`
- `true_top1_score`
- `true_score_entropy`

`N` is controlled by `--analysis-top-k-max`.

`target_layer_ahead_summary.csv` groups the same metrics by:

- `target_layer`
- `ahead`
- derived `source_layer`

`source_target_pair_summary.csv` keeps one row per exact source-target pair.

`source_layer_window_summary.csv` aggregates all valid future targets for the
same `source_layer`.

`distance_accuracy_correlation_by_ahead.csv` stores global correlation rows for
distance-vs-accuracy metrics.

## Gamma rows

`gamma_alpha_summary.csv` records the same comparison under
`h_gamma(alpha) = (1 - alpha) * h_t + alpha * h_s`.

## Reproducibility rules

- Read the dataset in file order.
- Do not shuffle.
- Keep the chat prefix only up to the last user turn.
- Use `apply_chat_template` when available.
- Keep `sample_hash` separate from `prompt_hash`.
- Record `hidden_source` in `metadata.json` as either `layer_input` or `gate_input`.
  - `layer_input`: capture at transformer-layer entry; prefetch source uses layer
    input; gate_pair/gamma true hidden remains gate input (legacy compatibility).
  - `gate_input`: prefetch source, distance endpoints, and gamma `h_s`/`h_t` all
    use MoE gate inputs.
