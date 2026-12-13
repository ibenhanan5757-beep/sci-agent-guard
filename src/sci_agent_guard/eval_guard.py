"""Blind AB/BA pairwise evaluation and deterministic optimal-stopping / peak-rollback.

Addresses two documented LLM evaluator failure modes:
1. Position and self-preference bias: items are anonymized and shuffled under an explicit PRNG seed,
   paired judgments are run in both orders (`A vs B` and `B vs A`), and directional disagreements
   collapse to `0.5` each (tie) rather than noisy wins.
2. Refinement loop degradation: multi-round critique loops terminate via deterministic rules
   (exit criterion met, score drop, plateau `< 0.30`, oscillation `new >= resolved`, or tier cap)
   and roll back to the highest-scoring round.
"""
from __future__ import annotations

import random
import statistics
import string
from typing import Any

TIER_ROUND_CAPS = {
    "budget": 2,
    "standard": 3,
    "max": 3,
}
PLATEAU_DELTA = 0.30


def blind_shuffle(item_ids: list[str], seed: int) -> list[dict[str, str]]:
    """Deterministically shuffle item IDs and assign blind labels `A, B, ...`."""
    shuffled = list(item_ids)
    random.Random(seed).shuffle(shuffled)
    alphabet = string.ascii_uppercase
    out: list[dict[str, str]] = []
    for idx, item_id in enumerate(shuffled):
        label = alphabet[idx] if idx < 26 else alphabet[idx // 26 - 1] + alphabet[idx % 26]
        out.append({"label": label, "id": item_id})
    return out


def aggregate_judge_panels(
    judge_outputs: list[dict[str, Any]],
    *,
    tie_margin: float = 0.5,
) -> list[dict[str, Any]]:
    """Aggregate blind panel outputs using median total score and majority gate rules."""
    per_item: dict[str, dict[str, Any]] = {}
    for judge in judge_outputs:
        passing = [row for row in judge.get("scores", []) if row.get("passed_gate", True)]
        peak = max((float(row.get("total", 0.0)) for row in passing), default=None)
        for row in judge.get("scores", []):
            iid = str(row["id"])
            bucket = per_item.setdefault(
                iid,
                {"totals": [], "k12": [], "fails": 0, "n": 0, "top_votes": 0, "defended": 0},
            )
            bucket["n"] += 1
            if judge.get("defended") == iid:
                bucket["defended"] += 1
            if not row.get("passed_gate", True):
                bucket["fails"] += 1
                continue
            total = float(row.get("total", 0.0))
            if peak is not None and total == peak:
                bucket["top_votes"] += 1
            criteria = row.get("criteria") or {}
            bucket["totals"].append(total)
            bucket["k12"].append(float(criteria.get("K1", 0.0)) + float(criteria.get("K2", 0.0)))

    summary: list[dict[str, Any]] = []
    for iid, d in per_item.items():
        disqualified = d["fails"] * 2 > d["n"]
        med = statistics.median(d["totals"]) if d["totals"] and not disqualified else 0.0
        med_k12 = statistics.median(d["k12"]) if d["k12"] and not disqualified else 0.0
        spread = (max(d["totals"]) - min(d["totals"])) if d["totals"] and not disqualified else 0.0
        summary.append(
            {
                "id": iid,
                "median": round(med, 3),
                "median_k12": round(med_k12, 3),
                "spread": round(spread, 3),
                "disqualified": disqualified,
                "n_judges": d["n"],
                "n_failed_gate": d["fails"],
                "top_votes": 0 if disqualified else d["top_votes"],
                "defended": 0 if disqualified else d["defended"],
            }
        )

    summary.sort(key=lambda x: (not x["disqualified"], x["median"], x["median_k12"], x["top_votes"]), reverse=True)
    top_score = summary[0]["median"] if summary and not summary[0]["disqualified"] else 0.0
    for row in summary:
        row["tied_for_first"] = (
            not row["disqualified"] and top_score > 0 and (top_score - row["median"]) <= tie_margin
        )
    return summary


def score_pairwise_abba(
    comparisons: list[dict[str, Any]],
    *,
    tie_margin: float = 0.5,
) -> dict[str, Any]:
    """Compute position-bias-corrected pairwise AB/BA points and order-flip diagnostics."""
    pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    pos_first_wins = 0
    pos_second_wins = 0
    total_directed = 0

    for comp in comparisons:
        a = str(comp["a"])
        b = str(comp["b"])
        winner = str(comp["winner"]).strip()
        key = tuple(sorted((a, b)))
        pairs.setdefault(key, []).append({"a": a, "b": b, "winner": winner})
        if winner == a:
            pos_first_wins += 1
            total_directed += 1
        elif winner == b:
            pos_second_wins += 1
            total_directed += 1

    points: dict[str, float] = {}
    pair_details: list[dict[str, Any]] = []
    consistent_pairs = 0

    for (x, y), runs in sorted(pairs.items()):
        points.setdefault(x, 0.0)
        points.setdefault(y, 0.0)
        winners = [r["winner"] for r in runs if r["winner"] in (x, y)]
        if len(runs) >= 2 and len(winners) == len(runs) and len(set(winners)) == 1:
            w = winners[0]
            points[w] += 1.0
            consistent_pairs += 1
            outcome = w
        else:
            points[x] += 0.5
            points[y] += 0.5
            outcome = "tie"
        pair_details.append({"pair": [x, y], "runs": len(runs), "outcome": outcome})

    ranking = sorted(points.items(), key=lambda kv: kv[1], reverse=True)
    is_tie = len(ranking) >= 2 and (ranking[0][1] - ranking[1][1]) <= tie_margin
    pos_bias_rate = (
        max(pos_first_wins, pos_second_wins) / total_directed if total_directed > 0 else 0.0
    )
    pair_count = len(pairs)
    consistency_rate = round(consistent_pairs / pair_count, 3) if pair_count > 0 else 1.0
    flip_rate = round(1.0 - (consistent_pairs / pair_count), 3) if pair_count > 0 else 0.0

    return {
        "ranking": [{"id": k, "points": v} for k, v in ranking],
        "is_top_tie": is_tie,
        "pair_count": pair_count,
        "consistent_pairs": consistent_pairs,
        "consistency_rate": consistency_rate,
        "flip_rate": flip_rate,
        "order_instability_warning": bool(pair_count > 0 and flip_rate > 0.40),
        "position_bias_rate": round(pos_bias_rate, 3),
        "position_bias_warning": pos_bias_rate > 0.70,
        "pairs": pair_details,
    }


def normalize_score(value: Any) -> float | None:
    """Normalize a 0..10 or 0..100 score onto the 0..10 scale."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    return round(num / 10.0, 3) if num > 10.0 else round(num, 3)


def _exit_criterion_met(entry: dict[str, Any], mode: str) -> bool:
    crit = entry.get("critical")
    major = entry.get("major")
    below_floor = int(entry.get("below_floor") or 0)
    score = normalize_score(entry.get("score"))
    if crit is None or major is None:
        return False
    if mode == "max":
        return int(crit) == 0 and int(major) <= 2 and below_floor == 0 and score is not None and score >= 8.0
    return int(crit) == 0 and int(major) <= 5 and below_floor == 0


def decide_loop(history: list[dict[str, Any]], *, mode: str = "standard") -> dict[str, Any]:
    """Evaluate iterative refinement rounds and determine CONTINUE/STOP plus peak rollback target."""
    m = (mode or "standard").lower()
    if m not in TIER_ROUND_CAPS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from budget, standard, or max.")

    ordered = sorted(history, key=lambda r: int(r.get("round", 0) or 0))
    decisions: list[dict[str, Any]] = []
    last_score: float | None = None
    last_family: str | None = None
    last_crit: int | None = None

    for idx, item in enumerate(ordered, 1):
        rnd = int(item.get("round", idx) or idx)
        score = normalize_score(item.get("score"))
        crit = int(item.get("critical") or 0)
        major = int(item.get("major") or 0)
        new_issues = item.get("new_issues")
        resolved_issues = item.get("resolved_issues")
        family = str(item.get("model_family") or "").strip() or None
        cross_family = bool(last_family and family and family != last_family)
        critical_resolved = bool(last_crit is not None and last_crit > 0 and crit == 0)

        cap = TIER_ROUND_CAPS[m] + (1 if crit > 0 else 0)
        action = "CONTINUE"
        reason = "within budget and improving"

        if _exit_criterion_met(item, m):
            action = "STOP"
            reason = "exit criteria met"
        elif not cross_family and not critical_resolved and score is not None and last_score is not None and score < last_score:
            action = "STOP"
            reason = f"score dropped ({last_score:.2f} -> {score:.2f}); rollback to peak"
        elif not cross_family and not critical_resolved and score is not None and last_score is not None and (score - last_score) < PLATEAU_DELTA:
            action = "STOP"
            reason = f"plateau ({score - last_score:+.2f} < {PLATEAU_DELTA:.2f})"
        elif (
            idx >= 2
            and crit == 0
            and new_issues is not None
            and resolved_issues is not None
            and int(new_issues) > 0
            and int(new_issues) >= int(resolved_issues)
        ):
            action = "STOP"
            reason = f"oscillation detected (new={new_issues} >= resolved={resolved_issues})"
        elif idx >= cap:
            action = "STOP"
            reason = f"reached tier round cap ({cap})"

        decisions.append(
            {
                "round": rnd,
                "score": score,
                "critical": crit,
                "major": major,
                "cross_family_boundary": cross_family,
                "critical_resolved_boundary": critical_resolved,
                "action": action,
                "reason": reason,
            }
        )
        if score is not None:
            last_score = score
        if family is not None:
            last_family = family
        last_crit = crit

    scored_rounds = [d for d in decisions if d["score"] is not None]
    best = max(scored_rounds, key=lambda d: (d["critical"] == 0, float(d["score"]), -d["round"])) if scored_rounds else (decisions[-1] if decisions else None)
    latest = decisions[-1] if decisions else None

    return {
        "mode": m,
        "action": latest["action"] if latest else "CONTINUE",
        "reason": latest["reason"] if latest else "no rounds recorded",
        "best_round": best["round"] if best else None,
        "best_score": best["score"] if best else None,
        "rollback_needed": bool(latest and best and latest["round"] != best["round"]),
        "history": decisions,
    }
