#!/usr/bin/env python3
"""Create compact run summaries and the first predictor diagnostic figures."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def make_figures(predictor_dir: Path, figure_dir: Path) -> list[str]:
    rows = read_csv(predictor_dir / "predictor_summary.csv")
    target_rows = read_csv(predictor_dir / "target_layer_ahead_summary.csv")
    if not rows:
        return []
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(figure_dir / name, dpi=160)
        plt.close()
        generated.append(name)

    # Main curve at the largest reported prefetch budget.
    max_k = max(f(row, "prefetch_k") for row in rows)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if f(row, "prefetch_k") == max_k:
            grouped[row["predictor"]].append(row)
    for predictor, values in sorted(grouped.items()):
        values.sort(key=lambda row: f(row, "ahead"))
        plt.plot([f(row, "ahead") for row in values], [f(row, "mean_recall") for row in values], marker="o", label=predictor)
    plt.xlabel("layer-ahead")
    plt.ylabel(f"Recall@{int(max_k)}")
    plt.title("Discrete predictor recall by layer-ahead")
    plt.legend()
    save("recall_by_ahead.png")

    curve_predictor = "transition" if any(row["predictor"] == "transition" for row in rows) else rows[0]["predictor"]
    for k in sorted({int(f(row, "prefetch_k")) for row in rows}):
        values = [row for row in rows if row["predictor"] == curve_predictor and int(f(row, "prefetch_k")) == k]
        values.sort(key=lambda row: f(row, "ahead"))
        plt.plot(
            [f(row, "ahead") for row in values],
            [f(row, "mean_recall") for row in values],
            marker="o",
            label=f"k={k}",
        )
    plt.xlabel("layer-ahead")
    plt.ylabel("recall")
    plt.title(f"Recall by ahead and prefetch-k ({curve_predictor})")
    plt.legend()
    save("recall_by_ahead_and_prefetch_k.png")

    if target_rows:
        # Heatmap for the strongest single predictor at max-k, with explicit
        # target-layer rows and ahead columns.
        predictor = "transition" if any(row["predictor"] == "transition" for row in target_rows) else target_rows[0]["predictor"]
        heat_rows = [row for row in target_rows if row["predictor"] == predictor and f(row, "prefetch_k") == max_k]
        layers = sorted({int(f(row, "target_layer")) for row in heat_rows})
        aheads = sorted({int(f(row, "ahead")) for row in heat_rows})
        if layers and aheads:
            matrix = [[float("nan") for _ in aheads] for _ in layers]
            layer_index = {value: index for index, value in enumerate(layers)}
            ahead_index = {value: index for index, value in enumerate(aheads)}
            for row in heat_rows:
                matrix[layer_index[int(f(row, "target_layer"))]][ahead_index[int(f(row, "ahead"))]] = f(row, "mean_recall")
            plt.imshow(matrix, aspect="auto", interpolation="nearest", origin="lower")
            plt.colorbar(label="recall")
            plt.xlabel("layer-ahead index")
            plt.ylabel("target layer")
            plt.xticks(range(len(aheads)), aheads)
            plt.title(f"Target-layer recall heatmap ({predictor}, k={int(max_k)})")
            save("target_layer_ahead_heatmap.png")

            best = []
            for layer in layers:
                candidates = [row for row in heat_rows if int(f(row, "target_layer")) == layer]
                if candidates:
                    best.append((layer, max(candidates, key=lambda row: f(row, "mean_recall"))))
            plt.plot([layer for layer, _ in best], [f(row, "ahead") for _, row in best], ".")
            plt.xlabel("target layer")
            plt.ylabel("best layer-ahead")
            plt.title(f"Validation/test best ahead by target layer ({predictor})")
            save("best_ahead_by_target_layer.png")

    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--predictor-dir", type=Path)
    parser.add_argument("--simulator-dir", type=Path)
    args = parser.parse_args()
    predictor_dir = args.predictor_dir or args.run_dir / "predictors"
    simulator_dir = args.simulator_dir or args.run_dir / "simulator"
    figures = make_figures(predictor_dir, args.run_dir / "figures")
    predictor_rows = read_csv(predictor_dir / "predictor_summary.csv")
    simulator_rows = read_csv(simulator_dir / "simulator_summary.csv")
    summary = {
        "schema_version": "trace_ahead_summary_v1",
        "run_dir": str(args.run_dir.resolve()),
        "predictor_rows": len(predictor_rows),
        "simulator_rows": len(simulator_rows),
        "figures": figures,
        "simulation_is_normalized": bool(simulator_rows),
        "unsupported_claims": ["Normalized simulator output is not real absolute TPOT."],
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
