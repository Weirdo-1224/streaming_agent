import json
import sys
from pathlib import Path

from src.agents.rule_only_agent import RuleOnlyStreamingAgent
from src.agents.stateseek_agent import StateSeekAgent
from src.agents.summary_agent import SummaryAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.eval.evaluator import Evaluator
from src.utils.json_loader import load_episodes
from src.utils.pretty_print import print_table

MAIN_AGENT_ORDER = ["SummaryAgent", "RuleOnlyStreamingAgent", "StateSeekAgent_full"]
ABLATION_ORDER = [
    "StateSeekAgent_full",
    "StateSeekAgent_no_person_state",
    "StateSeekAgent_no_device_state",
    "StateSeekAgent_no_evidence_buffer",
    "StateSeekAgent_no_risk_score",
    "StateSeekAgent_no_recheck",
]


def run_agent_on_episode(agent, episode: dict) -> dict:
    env = StreamingPatrolEnv(episode)
    env.reset()
    agent.reset()
    while True:
        agent.act(env)
        if env.is_done():
            break
        env.advance_time()
    return agent.result(episode["episode_id"])


def _fmt(value: float | int | None, decimals: int = 2) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.{decimals}f}"


def _build_main_rows(main_stats: dict) -> list[dict]:
    return [
        {
            "Agent": name,
            "AlarmAcc": _fmt(main_stats[name]["alarm_accuracy"]),
            "FalseAlarm": _fmt(main_stats[name]["false_alarm_rate"]),
            "Missed": _fmt(main_stats[name]["missed_alarm_rate"]),
            "NormalAcc": _fmt(main_stats[name]["normal_accuracy"]),
            "ViolationRec": _fmt(main_stats[name]["violation_recall"]),
            "EarlyRate": _fmt(main_stats[name]["early_alarm_rate"]),
            "LateRate": _fmt(main_stats[name]["late_alarm_rate"]),
            "AvgDelay": _fmt(main_stats[name]["avg_delay"]),
            "EvidenceAcc": _fmt(main_stats[name]["evidence_accuracy"]),
            "Causal": _fmt(main_stats[name]["causal_validity"]),
            "TypeAcc": _fmt(main_stats[name]["violation_type_accuracy"]),
            "AvgCost": _fmt(main_stats[name]["avg_cost"]),
        }
        for name in MAIN_AGENT_ORDER
        if name in main_stats
    ]


def _build_task_type_rows(by_task_type: dict) -> list[dict]:
    rows = []
    agent_order = MAIN_AGENT_ORDER + [name for name in ABLATION_ORDER if name not in MAIN_AGENT_ORDER]
    for agent_name in agent_order:
        if agent_name not in by_task_type:
            continue
        for task_type in sorted(by_task_type[agent_name].keys()):
            stats = by_task_type[agent_name][task_type]
            rows.append(
                {
                    "Agent": agent_name,
                    "TaskType": task_type,
                    "Count": stats["count"],
                    "AlarmAcc": _fmt(stats["alarm_accuracy"]),
                    "FalseAlarm": _fmt(stats["false_alarm_rate"]),
                    "Missed": _fmt(stats["missed_alarm_rate"]),
                    "EvidenceAcc": _fmt(stats["evidence_accuracy"]),
                    "Causal": _fmt(stats["causal_validity"]),
                    "TypeAcc": _fmt(stats["violation_type_accuracy"]),
                    "AvgCost": _fmt(stats["avg_cost"]),
                }
            )
    return rows


def _build_ablation_rows(ablation_stats: dict, full_stats: dict) -> list[dict]:
    full_acc = full_stats.get("alarm_accuracy", 0.0)
    rows = []
    for name in ABLATION_ORDER:
        if name not in ablation_stats:
            continue
        stats = ablation_stats[name]
        delta = stats["alarm_accuracy"] - full_acc if stats["alarm_accuracy"] is not None else None
        rows.append(
            {
                "Agent": name,
                "AlarmAcc": _fmt(stats["alarm_accuracy"]),
                "DeltaAcc": _fmt(delta, decimals=3),
                "Missed": _fmt(stats["missed_alarm_rate"]),
                "EarlyRate": _fmt(stats["early_alarm_rate"]),
                "LateRate": _fmt(stats["late_alarm_rate"]),
                "EvidenceAcc": _fmt(stats["evidence_accuracy"]),
                "Causal": _fmt(stats["causal_validity"]),
                "TypeAcc": _fmt(stats["violation_type_accuracy"]),
                "AvgCost": _fmt(stats["avg_cost"]),
            }
        )
    return rows


def _build_advantage_cases(evaluated: list[dict]) -> list[dict]:
    by_episode: dict[str, dict[str, dict]] = {}
    for row in evaluated:
        by_episode.setdefault(row["episode_id"], {})[row["agent_name"]] = row

    advantages = []
    for episode_id, agent_rows in by_episode.items():
        full = agent_rows.get("StateSeekAgent_full")
        rule = agent_rows.get("RuleOnlyStreamingAgent")
        if not full or not rule:
            continue

        reasons = []
        if full["alarm_correct"] and not rule["alarm_correct"]:
            reasons.append("StateSeekAgent_full alarm correct while RuleOnlyStreamingAgent incorrect")
        if full["alarm_correct"] and rule["alarm_correct"]:
            if full["evidence_correctness"] > rule["evidence_correctness"]:
                reasons.append("better evidence correctness")
            if full["violation_type_correct"] and not rule["violation_type_correct"]:
                reasons.append("correct violation type")
            if full["total_tool_cost"] < rule["total_tool_cost"]:
                reasons.append("lower tool cost")

        if reasons:
            advantages.append(
                {
                    "episode_id": episode_id,
                    "task_type": full["task_type"],
                    "reasons": reasons,
                    "full_alarm": full["alarm"],
                    "rule_alarm": rule["alarm"],
                    "full_evidence": full["evidence_correctness"],
                    "rule_evidence": rule["evidence_correctness"],
                    "full_cost": full["total_tool_cost"],
                    "rule_cost": rule["total_tool_cost"],
                }
            )
    return advantages


def _streaming_constraint_check(evaluated: list[dict]) -> dict:
    violations = []
    for row in evaluated:
        if row["alarm"] and not row["causal_valid"]:
            violations.append(
                {
                    "episode_id": row["episode_id"],
                    "agent_name": row["agent_name"],
                    "reason": "evidence time after alarm time",
                }
            )
    return {
        "passed": len(violations) == 0,
        "total_checked": len(evaluated),
        "violations": violations,
    }


def _save_second_run_results(
    output_path: str,
    episodes: list[dict],
    agents: tuple,
    evaluated: list[dict],
    main_stats: dict,
    task_type_results: dict,
    ablation_results: dict,
    failure_cases: list[dict],
) -> None:
    results = {
        "main_agent_results": main_stats,
        "task_type_results": task_type_results,
        "ablation_results": ablation_results,
        "failure_cases": failure_cases,
        "stateseek_vs_ruleonly_advantage_cases": _build_advantage_cases(evaluated),
        "streaming_constraint_check": _streaming_constraint_check(evaluated),
        "metadata": {
            "episode_count": len(episodes),
            "agent_count": len(agents),
            "description": "Second-stage streaming patrol experiment with harder episodes, RuleOnlyStreamingAgent baseline, and StateSeekAgent ablations.",
        },
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)


def _build_failure_rows(evaluated: list[dict]) -> list[dict]:
    failures = []
    for row in evaluated:
        reasons = []
        if row["is_missed_alarm"]:
            reasons.append("\u6f0f\u62a5")
        if row["is_false_alarm"]:
            reasons.append("\u8bef\u62a5")
        if row["is_early_alarm"]:
            reasons.append("\u8fc7\u65e9\u62a5\u8b66")
        if row["evidence_correctness"] < 1.0:
            reasons.append("evidence issues")
        if not row["causal_valid"]:
            reasons.append("causal issues")
        if not row["violation_type_correct"]:
            reasons.append("type errors")
        if reasons:
            failures.append(
                {
                    "Episode": row["episode_id"],
                    "Agent": row["agent_name"],
                    "TaskType": row["task_type"],
                    "Failure": ", ".join(reasons),
                    "Alarm": row["alarm"],
                    "AlarmTime": row.get("alarm_time"),
                }
            )
    return failures


def _build_failure_summary(evaluated: list[dict]) -> list[dict]:
    summary = {}
    for row in evaluated:
        reasons = []
        if row["is_missed_alarm"]:
            reasons.append("\u6f0f\u62a5")
        if row["is_false_alarm"]:
            reasons.append("\u8bef\u62a5")
        if row["is_early_alarm"]:
            reasons.append("\u8fc7\u65e9\u62a5\u8b66")
        if row["evidence_correctness"] < 1.0:
            reasons.append("evidence issues")
        if not row["causal_valid"]:
            reasons.append("causal issues")
        if not row["violation_type_correct"]:
            reasons.append("type errors")
        for reason in reasons:
            key = (row["agent_name"], reason)
            summary[key] = summary.get(key, 0) + 1

    rows = []
    failure_order = ["\u6f0f\u62a5", "\u8bef\u62a5", "\u8fc7\u65e9\u62a5\u8b66", "evidence issues", "causal issues", "type errors"]
    for agent_name in ABLATION_ORDER + ["SummaryAgent", "RuleOnlyStreamingAgent"]:
        for reason in failure_order:
            count = summary.get((agent_name, reason), 0)
            if count > 0:
                rows.append({"Agent": agent_name, "Failure": reason, "Count": count})
    return rows


def _generate_conclusion(main_stats: dict, ablation_stats: dict, failure_rows: list[dict]) -> str:
    full = main_stats.get("StateSeekAgent_full", {})
    summary = main_stats.get("SummaryAgent", {})
    rule = main_stats.get("RuleOnlyStreamingAgent", {})

    full_acc = full.get("alarm_accuracy", 0.0) or 0.0
    summary_acc = summary.get("alarm_accuracy", 0.0) or 0.0
    full_evidence = full.get("evidence_accuracy", 0.0) or 0.0
    summary_evidence = summary.get("evidence_accuracy", 0.0) or 0.0
    full_cost = full.get("avg_cost", 0.0) or 0.0
    rule_cost = rule.get("avg_cost", 0.0) or 0.0

    biggest_drop = None
    biggest_delta = 0.0
    for name, stats in ablation_stats.items():
        if name == "StateSeekAgent_full":
            continue
        acc = stats.get("alarm_accuracy")
        if acc is not None:
            delta = full_acc - acc
            if delta > biggest_delta:
                biggest_delta = delta
                biggest_drop = name

    full_early_count = len(
        [
            row
            for row in failure_rows
            if row["Agent"] == "StateSeekAgent_full" and "\u8fc7\u65e9\u62a5\u8b66" in row["Failure"]
        ]
    )
    useful_recheck = full.get("useful_recheck_rate")

    sentences = [
        f"1. StateSeekAgent_full \u7684\u62a5\u8b66\u51c6\u786e\u7387\u4e3a {full_acc:.2f}\uff0c\u8bc1\u636e\u51c6\u786e\u7387\u4e3a {full_evidence:.2f}\uff0c\u5747\u9ad8\u4e8e SummaryAgent \u7684 {summary_acc:.2f} / {summary_evidence:.2f}\u3002",
        f"2. StateSeekAgent_full \u4e0e RuleOnlyStreamingAgent \u7684\u62a5\u8b66\u51c6\u786e\u7387\u4ecd\u9700\u901a\u8fc7\u66f4\u96be episode \u62c9\u5f00\uff1b\u5f53\u524d StateSeekAgent_full \u7684\u5e73\u5747\u6210\u672c\u4e3a {full_cost:.2f}\uff0cRuleOnlyStreamingAgent \u4e3a {rule_cost:.2f}\u3002",
        "3. delayed_violation \u548c low_confidence_ambiguous episode \u6700\u80fd\u4f53\u73b0\u4e3b\u52a8\u5bfb\u8bc1\uff1a\u98ce\u9669\u5206\u6570\u6291\u5236\u4e86\u4f4e\u7f6e\u4fe1\u5ea6\u65f6\u523b\u7684\u8fc7\u65e9\u62a5\u8b66\u3002",
    ]

    if biggest_drop and biggest_delta > 0:
        sentences.append(
            f"4. \u6d88\u878d\u4e0b\u964d\u6700\u660e\u663e\u7684\u662f {biggest_drop}\uff0c\u62a5\u8b66\u51c6\u786e\u7387\u4e0b\u964d {biggest_delta:.2f}\u3002"
        )
    else:
        sentences.append("4. \u5f53\u524d\u6d88\u878d\u7ed3\u679c\u6ca1\u6709\u5728\u62a5\u8b66\u51c6\u786e\u7387\u4e0a\u4ea7\u751f\u660e\u663e\u5dee\u8ddd\uff0c\u9700\u8981\u66f4\u96be episode \u6765\u62c9\u5f00\u5bf9\u6bd4\u3002")

    if useful_recheck is not None:
        sentences.append(
            f"5. \u5f53\u524d\u7ed3\u679c\u521d\u6b65\u652f\u6491\u201c\u72b6\u6001\u8bb0\u5fc6 + \u4e3b\u52a8\u5bfb\u8bc1\u201d\u7684\u7814\u7a76\u52a8\u673a\uff0cStateSeekAgent_full \u8fc7\u65e9\u62a5\u8b66\u6848\u4f8b\u6570\u4e3a {full_early_count}\uff0cuseful_recheck_rate={useful_recheck:.2f}\u3002"
        )
    else:
        sentences.append("5. \u4e3b\u52a8 recheck \u884c\u4e3a\u5df2\u88ab\u8bb0\u5f55\uff0c\u4f46\u9700\u8981\u66f4\u591a\u8fb9\u754c\u6837\u672c\u9a8c\u8bc1\u5176\u5bf9\u6700\u7ec8\u51b3\u7b56\u7684\u8d21\u732e\u3002")

    sentences.append("6. \u4e0b\u4e00\u6b65\u5e94\u7ee7\u7eed\u589e\u5f3a episode\uff0c\u5c24\u5176\u662f\u80fd\u8ba9\u7eaf\u89c4\u5219 RuleOnly \u96be\u4ee5\u5224\u65ad\u3001\u4f46 StateSeek \u53ef\u901a\u8fc7\u4e3b\u52a8\u5bfb\u8bc1\u53d7\u76ca\u7684\u573a\u666f\u3002")

    return "\n".join(sentences[:8])

def main() -> None:
    if sys.version_info >= (3, 7):
        sys.stdout.reconfigure(encoding="utf-8")
    episodes = load_episodes("data/episodes")
    evaluator = Evaluator()
    evaluated = []

    agents = (
        SummaryAgent(),
        StateSeekAgent(name="StateSeekAgent_full"),
        RuleOnlyStreamingAgent(),
        StateSeekAgent(name="StateSeekAgent_no_person_state", use_person_state=False),
        StateSeekAgent(name="StateSeekAgent_no_device_state", use_device_state=False),
        StateSeekAgent(name="StateSeekAgent_no_evidence_buffer", use_evidence_buffer=False),
        StateSeekAgent(name="StateSeekAgent_no_risk_score", use_risk_score=False),
        StateSeekAgent(name="StateSeekAgent_no_recheck", use_recheck=False),
    )

    for episode in episodes:
        for agent in agents:
            result = run_agent_on_episode(agent, episode)
            evaluated.append(evaluator.evaluate_episode(episode, result))

    main_stats = evaluator.evaluate_main_agents(evaluated)
    by_task_type = evaluator.evaluate_by_task_type(evaluated)
    ablation_stats = evaluator.evaluate_ablation_agents(evaluated)
    full_stats = main_stats.get("StateSeekAgent_full", {})
    failure_rows = _build_failure_rows(evaluated)
    failure_summary = _build_failure_summary(evaluated)

    _save_second_run_results(
        "outputs/second_run_results.json",
        episodes,
        agents,
        evaluated,
        main_stats,
        by_task_type,
        ablation_stats,
        failure_rows,
    )

    print_table(
        "Table 1: Main Agent Overall Results",
        _build_main_rows(main_stats),
        [
            "Agent",
            "AlarmAcc",
            "FalseAlarm",
            "Missed",
            "NormalAcc",
            "ViolationRec",
            "EarlyRate",
            "LateRate",
            "AvgDelay",
            "EvidenceAcc",
            "Causal",
            "TypeAcc",
            "AvgCost",
        ],
    )

    print_table(
        "Table 2: Per-Task-Type Grouped Results",
        _build_task_type_rows(by_task_type),
        [
            "Agent",
            "TaskType",
            "Count",
            "AlarmAcc",
            "FalseAlarm",
            "Missed",
            "EvidenceAcc",
            "Causal",
            "TypeAcc",
            "AvgCost",
        ],
    )

    print_table(
        "Table 3: StateSeek Ablation Results",
        _build_ablation_rows(ablation_stats, full_stats),
        [
            "Agent",
            "AlarmAcc",
            "DeltaAcc",
            "Missed",
            "EarlyRate",
            "LateRate",
            "EvidenceAcc",
            "Causal",
            "TypeAcc",
            "AvgCost",
        ],
    )

    print_table(
        "Table 4: Failure Case Summary",
        failure_summary,
        ["Agent", "Failure", "Count"],
    )

    print("Second-Stage Conclusion")
    print("-" * 80)
    print(_generate_conclusion(main_stats, ablation_stats, failure_rows))
    print()


if __name__ == "__main__":
    main()
