#!/usr/bin/env python3
"""Build prefetch model cards and cross-model comparison tables.

Reads gate_input_ahead_prefetch_v1 run directories and writes:
  <run>/characterization/model_card.json
  <run>/characterization/decay_curve.csv
  <run>/characterization/decay_fit.json
  <run>/characterization/common_support_curve.csv
  <output>/comparison.csv
  <output>/comparison.md
  <output>/cards/<family>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "prefetch_model_card_v1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        action="append",
        required=True,
        help="Path to a gate_input_ahead_prefetch run directory. Repeatable.",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Directory for multi-run comparison artifacts.",
    )
    p.add_argument(
        "--tau",
        action="append",
        type=float,
        default=None,
        help="Recall threshold for a*(tau). Repeatable. Default: 0.6 and 0.5.",
    )
    p.add_argument(
        "--common-support-a-max",
        type=int,
        default=None,
        help=(
            "Max ahead used to define common support targets. "
            "Default: min(max_ahead, n_moe_layers-1)."
        ),
    )
    return p.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def to_float(x: str | None) -> float | None:
    if x is None or x == "":
        return None
    return float(x)


def to_int(x: str | None) -> int | None:
    if x is None or x == "":
        return None
    return int(float(x))


def parse_layer_span(spec: str) -> tuple[int, int]:
    """Parse '1-26' or '0-47' into inclusive endpoints."""
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", spec)
    if not m:
        raise ValueError(f"Unrecognized layer span: {spec!r}")
    lo, hi = int(m.group(1)), int(m.group(2))
    if hi < lo:
        raise ValueError(f"Invalid layer span: {spec!r}")
    return lo, hi


def n_layers_from_span(spec: str) -> int:
    lo, hi = parse_layer_span(spec)
    return hi - lo + 1


def pick_recall_column(fieldnames: list[str], top_k: int) -> str:
    preferred = f"mean_recall_at_pred_top{top_k}"
    if preferred in fieldnames:
        return preferred
    # Fall back to largest available mean_recall_at_pred_topN
    candidates: list[tuple[int, str]] = []
    for name in fieldnames:
        m = re.fullmatch(r"mean_recall_at_pred_top(\d+)", name)
        if m:
            candidates.append((int(m.group(1)), name))
    if not candidates:
        raise KeyError("No mean_recall_at_pred_topN column found")
    candidates.sort()
    return candidates[-1][1]


def linear_fit(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    n = len(xs)
    if n < 2:
        return {"intercept": None, "slope": None, "r2": None}
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    ss_xx = sum((x - mean_x) ** 2 for x in xs)
    ss_yy = sum((y - mean_y) ** 2 for y in ys)
    ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if ss_xx <= 0 or ss_yy <= 0:
        return {"intercept": mean_y, "slope": 0.0, "r2": 0.0}
    slope = ss_xy / ss_xx
    intercept = mean_y - slope * mean_x
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_yy if ss_yy > 0 else 0.0
    return {"intercept": intercept, "slope": slope, "r2": r2}


def exp_half_life_fit(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    """Fit y ≈ c + (y0-c)*exp(-x/tau) with c=min(y), via log-linear on (y-c)."""
    if len(xs) < 3:
        return {"floor": None, "scale": None, "tau": None, "half_life": None, "r2": None}
    floor = min(ys)
    # Avoid log(0); lift floor slightly below min if needed
    eps = 1e-6
    adj_floor = floor - eps if floor > 0 else floor - 1e-3
    zs = []
    valid_x = []
    for x, y in zip(xs, ys):
        d = y - adj_floor
        if d <= 0:
            continue
        zs.append(math.log(d))
        valid_x.append(x)
    if len(valid_x) < 2:
        return {
            "floor": floor,
            "scale": None,
            "tau": None,
            "half_life": None,
            "r2": None,
        }
    fit = linear_fit(valid_x, zs)  # log(y-c) = log(scale) + slope * x, slope=-1/tau
    if fit["slope"] is None or fit["slope"] >= 0:
        return {
            "floor": floor,
            "scale": None,
            "tau": None,
            "half_life": None,
            "r2": fit["r2"],
        }
    tau = -1.0 / fit["slope"]
    scale = math.exp(fit["intercept"]) if fit["intercept"] is not None else None
    # r2 in original y-space
    preds = [adj_floor + scale * math.exp(-x / tau) for x in xs]
    mean_y = sum(ys) / len(ys)
    ss_yy = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    r2 = 1.0 - ss_res / ss_yy if ss_yy > 0 else 0.0
    return {
        "floor": adj_floor,
        "scale": scale,
        "tau": tau,
        "half_life": tau * math.log(2.0),
        "r2": r2,
    }


def a_star(curve: list[tuple[int, float]], tau: float) -> int | None:
    """Largest ahead with R(a) >= tau, requiring prefix monotonic eligibility."""
    ok = [a for a, r in curve if r >= tau]
    return max(ok) if ok else None


@dataclass
class CurvePoint:
    ahead: int
    count: int
    recall: float
    weighted_recall: float


def load_full_curve(run_dir: Path, recall_col: str) -> list[CurvePoint]:
    rows = read_csv_dicts(run_dir / "ahead_summary.csv")
    points: list[CurvePoint] = []
    for row in rows:
        ahead = to_int(row.get("ahead"))
        if ahead is None:
            continue
        recall = to_float(row.get(recall_col))
        wrec = to_float(row.get("mean_weighted_recall"))
        count = to_int(row.get("count")) or 0
        if recall is None or wrec is None:
            continue
        points.append(
            CurvePoint(
                ahead=ahead,
                count=count,
                recall=recall,
                weighted_recall=wrec,
            )
        )
    points.sort(key=lambda p: p.ahead)
    return points


def load_common_support_curve(
    run_dir: Path,
    recall_col: str,
    a_ref: int,
) -> list[CurvePoint]:
    rows = read_csv_dicts(run_dir / "target_layer_ahead_summary.csv")
    # target -> ahead -> (count, recall, wrec)
    by_target: dict[int, dict[int, tuple[int, float, float]]] = {}
    for row in rows:
        target = to_int(row.get("target_layer"))
        ahead = to_int(row.get("ahead"))
        if target is None or ahead is None:
            continue
        if ahead < 1 or ahead > a_ref:
            continue
        recall = to_float(row.get(recall_col))
        wrec = to_float(row.get("mean_weighted_recall"))
        count = to_int(row.get("count")) or 0
        if recall is None or wrec is None or count <= 0:
            continue
        by_target.setdefault(target, {})[ahead] = (count, recall, wrec)

    eligible = [
        t
        for t, amap in by_target.items()
        if all(a in amap for a in range(1, a_ref + 1))
    ]
    if not eligible:
        return []

    out: list[CurvePoint] = []
    for ahead in range(1, a_ref + 1):
        num_r = den = num_w = 0.0
        for t in eligible:
            c, r, w = by_target[t][ahead]
            num_r += c * r
            num_w += c * w
            den += c
        out.append(
            CurvePoint(
                ahead=ahead,
                count=int(den),
                recall=num_r / den,
                weighted_recall=num_w / den,
            )
        )
    return out


def fit_bundle(points: list[CurvePoint], taus: list[float]) -> dict[str, Any]:
    xs = [float(p.ahead) for p in points]
    ys = [p.recall for p in points]
    lin = linear_fit(xs, ys)
    exp = exp_half_life_fit(xs, ys)
    curve = [(p.ahead, p.recall) for p in points]
    a_stars = {}
    for tau in taus:
        key = f"a_star_{str(tau).replace('.', '_')}"
        a_stars[key] = a_star(curve, tau)
    return {
        "n_points": len(points),
        "R_at_1": points[0].recall if points else None,
        "R_at_max": points[-1].recall if points else None,
        "weighted_R_at_1": points[0].weighted_recall if points else None,
        "weighted_R_at_max": points[-1].weighted_recall if points else None,
        "delta_R": (
            points[0].recall - points[-1].recall if len(points) >= 2 else None
        ),
        "linear_intercept": lin["intercept"],
        "linear_slope_per_layer": lin["slope"],
        "linear_slope_pp_per_layer": (
            None if lin["slope"] is None else 100.0 * lin["slope"]
        ),
        "linear_r2": lin["r2"],
        "exp_half_life_layers": exp["half_life"],
        "exp_tau_layers": exp["tau"],
        "exp_r2": exp["r2"],
        **a_stars,
    }


def write_curve_csv(path: Path, points: list[CurvePoint], horizon: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "ahead",
                "ahead_norm",
                "count",
                "recall",
                "weighted_recall",
            ],
        )
        w.writeheader()
        for p in points:
            w.writerow(
                {
                    "ahead": p.ahead,
                    "ahead_norm": p.ahead / horizon if horizon else "",
                    "count": p.count,
                    "recall": p.recall,
                    "weighted_recall": p.weighted_recall,
                }
            )


def characterize_run(
    run_dir: Path,
    taus: list[float],
    common_a_max: int | None,
) -> dict[str, Any]:
    meta = load_json(run_dir / "metadata.json")
    ahead_rows = read_csv_dicts(run_dir / "ahead_summary.csv")
    if not ahead_rows:
        raise SystemExit(f"Empty ahead_summary.csv in {run_dir}")

    top_k = int(meta.get("top_k") or meta.get("analysis_top_k_max") or 6)
    recall_col = pick_recall_column(list(ahead_rows[0].keys()), top_k)
    analysis_top_k = int(re.search(r"top(\d+)$", recall_col).group(1))

    gate_spec = meta.get("gate_layers") or meta.get("target_layers")
    n_moe = n_layers_from_span(str(gate_spec))
    horizon = max(n_moe - 1, 1)
    full = load_full_curve(run_dir, recall_col)
    max_ahead = max(p.ahead for p in full) if full else 0
    a_ref = common_a_max or min(max_ahead, horizon)
    common = load_common_support_curve(run_dir, recall_col, a_ref)

    full_fit = fit_bundle(full, taus)
    common_fit = fit_bundle(common, taus) if common else None

    def normalize_a_stars(fit: dict[str, Any] | None) -> dict[str, Any]:
        if not fit:
            return {}
        out = {}
        for k, v in fit.items():
            if k.startswith("a_star_") and v is not None:
                out[k + "_norm"] = v / horizon
            elif k.startswith("a_star_"):
                out[k + "_norm"] = None
        if fit.get("exp_half_life_layers") is not None:
            out["exp_half_life_norm"] = fit["exp_half_life_layers"] / horizon
        return out

    card: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_dir": str(run_dir.resolve()),
        "identity": {
            "model_family": meta.get("model_family"),
            "model_type": meta.get("model_type"),
            "model_name_or_path": meta.get("model_name_or_path"),
            "dataset_path": meta.get("dataset_path"),
            "max_samples": meta.get("max_samples"),
            "processed_samples": meta.get("processed_samples"),
            "max_input_tokens": meta.get("max_input_tokens"),
            "max_new_tokens": meta.get("max_new_tokens"),
            "predictor": "training_free_gate_reuse",
            "capture_point": meta.get("capture_point"),
            "prediction_rule": meta.get("prediction_rule"),
            "created_at": meta.get("created_at"),
        },
        "architecture": {
            "n_moe_layers": n_moe,
            "gate_layers": gate_spec,
            "routed_experts": meta.get("routed_experts"),
            "top_k": top_k,
            "analysis_top_k": analysis_top_k,
            "recall_column": recall_col,
            "hidden_size": meta.get("hidden_size"),
            "max_ahead": max_ahead,
            "ahead_horizon": horizon,
        },
        "predictability_full": {
            **full_fit,
            **normalize_a_stars(full_fit),
        },
        "predictability_common_support": {
            "a_ref": a_ref,
            "n_eligible_targets_note": (
                "Recomputed from target_layer_ahead_summary over targets "
                f"that support all ahead in 1..{a_ref}."
            ),
            **(common_fit or {}),
            **normalize_a_stars(common_fit),
        },
        "value_system_placeholders": {
            "p_miss_star": None,
            "t_slot_ms": None,
            "t_xfer_ms": None,
            "timely_window_W": None,
            "a_sys_star": None,
            "delta_tpot_idle_pct": None,
        },
    }

    out_dir = run_dir / "characterization"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_curve_csv(out_dir / "decay_curve.csv", full, float(horizon))
    if common:
        write_curve_csv(out_dir / "common_support_curve.csv", common, float(horizon))
    (out_dir / "decay_fit.json").write_text(
        json.dumps(
            {
                "full": full_fit,
                "common_support": common_fit,
                "a_ref": a_ref,
                "ahead_horizon": horizon,
                "recall_column": recall_col,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    (out_dir / "model_card.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n"
    )
    return card


def comparison_row(card: dict[str, Any]) -> dict[str, Any]:
    ident = card["identity"]
    arch = card["architecture"]
    full = card["predictability_full"]
    common = card["predictability_common_support"]
    return {
        "model_family": ident.get("model_family"),
        "dataset_path": ident.get("dataset_path"),
        "predictor": ident.get("predictor"),
        "n_moe_layers": arch.get("n_moe_layers"),
        "top_k": arch.get("top_k"),
        "routed_experts": arch.get("routed_experts"),
        "max_ahead": arch.get("max_ahead"),
        "ahead_horizon": arch.get("ahead_horizon"),
        "R1_full": full.get("R_at_1"),
        "Rmax_full": full.get("R_at_max"),
        "delta_R_full": full.get("delta_R"),
        "slope_pp_full": full.get("linear_slope_pp_per_layer"),
        "half_life_full": full.get("exp_half_life_layers"),
        "half_life_norm_full": full.get("exp_half_life_norm"),
        "a_star_0_6_full": full.get("a_star_0_6"),
        "a_star_0_6_norm_full": full.get("a_star_0_6_norm"),
        "R1_common": common.get("R_at_1"),
        "Rmax_common": common.get("R_at_max"),
        "delta_R_common": common.get("delta_R"),
        "slope_pp_common": common.get("linear_slope_pp_per_layer"),
        "half_life_common": common.get("exp_half_life_layers"),
        "half_life_norm_common": common.get("exp_half_life_norm"),
        "a_star_0_6_common": common.get("a_star_0_6"),
        "a_star_0_6_norm_common": common.get("a_star_0_6_norm"),
        "common_a_ref": common.get("a_ref"),
        "run_dir": card.get("run_dir"),
    }


def write_comparison(output_dir: Path, cards: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = output_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    rows = [comparison_row(c) for c in cards]
    fieldnames = list(rows[0].keys()) if rows else []
    with (output_dir / "comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    for card in cards:
        family = card["identity"].get("model_family") or "model"
        (cards_dir / f"{family}.json").write_text(
            json.dumps(card, indent=2, ensure_ascii=False) + "\n"
        )

    lines = [
        "# Prefetch characterization comparison",
        "",
        f"schema: `{SCHEMA_VERSION}`",
        "",
        "| model | L | k | E | R(1) full | ΔR full | slope pp/L | half-life | a*(0.6) | a*_norm | R(1) common | slope common |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        def fmt(x: Any, nd: int = 3) -> str:
            if x is None or x == "":
                return ""
            if isinstance(x, float):
                return f"{x:.{nd}f}"
            return str(x)

        lines.append(
            "| {model} | {L} | {k} | {E} | {R1} | {dR} | {slope} | {hl} | {astar} | {astarn} | {R1c} | {slopec} |".format(
                model=r["model_family"],
                L=r["n_moe_layers"],
                k=r["top_k"],
                E=r["routed_experts"],
                R1=fmt(r["R1_full"]),
                dR=fmt(r["delta_R_full"]),
                slope=fmt(r["slope_pp_full"], 2),
                hl=fmt(r["half_life_full"], 1),
                astar=fmt(r["a_star_0_6_full"], 0),
                astarn=fmt(r["a_star_0_6_norm_full"]),
                R1c=fmt(r["R1_common"]),
                slopec=fmt(r["slope_pp_common"], 2),
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `ahead_norm = ahead / (n_moe_layers - 1)`.",
            "- Prefer common-support columns when comparing decay slopes across models.",
            "- Half-life is an extrapolative fit parameter, not an achievable horizon.",
            "",
        ]
    )
    (output_dir / "comparison.md").write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    taus = args.tau if args.tau else [0.6, 0.5]
    cards = []
    for run in args.run_dir:
        run_dir = Path(run)
        if not (run_dir / "metadata.json").exists():
            raise SystemExit(f"Missing metadata.json: {run_dir}")
        card = characterize_run(run_dir, taus, args.common_support_a_max)
        cards.append(card)
        print(f"wrote {run_dir / 'characterization' / 'model_card.json'}")
    out = Path(args.output_dir)
    write_comparison(out, cards)
    print(f"wrote {out / 'comparison.csv'}")
    print(f"wrote {out / 'comparison.md'}")


if __name__ == "__main__":
    main()
