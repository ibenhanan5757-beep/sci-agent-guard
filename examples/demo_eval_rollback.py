"""Demonstration: AB/BA position-bias correction and oscillation rollback."""
from __future__ import annotations

from sci_agent_guard.eval_guard import decide_loop, score_pairwise_abba


def main() -> None:
    comparisons = [
        {"a": "C1", "b": "C2", "winner": "C1"},
        {"a": "C2", "b": "C1", "winner": "C2"},  # Position bias: always picks first slot -> tie
        {"a": "C1", "b": "C3", "winner": "C1"},
        {"a": "C3", "b": "C1", "winner": "C1"},  # Consistent win for C1
    ]
    abba = score_pairwise_abba(comparisons)
    print("AB/BA ranking:", abba["ranking"], "| position_bias_warning:", abba["position_bias_warning"])

    rounds = [
        {"round": 1, "score": 7.2, "critical": 1, "major": 4, "new_issues": 5, "resolved_issues": 0},
        {"round": 2, "score": 8.3, "critical": 0, "major": 2, "new_issues": 1, "resolved_issues": 4},
        {"round": 3, "score": 7.9, "critical": 0, "major": 3, "new_issues": 3, "resolved_issues": 2},
    ]
    decision = decide_loop(rounds, mode="standard")
    print("Loop action:", decision["action"], "| best_round:", decision["best_round"], "| rollback:", decision["rollback_needed"])


if __name__ == "__main__":
    main()
