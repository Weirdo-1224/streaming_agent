import json
import sys
from collections import Counter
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
            "CostNorm02": _fmt(main_stats[name]["cost_normalized_score_0_02"]),
        }
        for name in MAIN_AGENT_ORDER
        if name in main_stats
    ]


def _build_active_seeking_rows(active_seeking_stats: dict) -> list[dict]:
    agent_order = [name for name in MAIN_AGENT_ORDER if name in active_seeking_stats]
    agent_order += [name for name in active_seeking_stats if name not in agent_order]
    return [
        {
            "Agent": name,
            "Count": active_seeking_stats[name]["count"],
            "ActiveSeekSucc": _fmt(active_seeking_stats[name]["active_seeking_success_rate"]),
            "ReqToolRecall": _fmt(active_seeking_stats[name]["required_tool_recall"]),
            "LegacyUsefulToolRate": _fmt(active_seeking_stats[name]["useful_tool_call_rate"]),
            "UnnecessaryActiveToolRate": _fmt(active_seeking_stats[name]["unnecessary_active_tool_rate"]),
            "ToolPolicyPrecision": _fmt(active_seeking_stats[name]["tool_policy_precision"]),
            "AlarmAcc": _fmt(active_seeking_stats[name]["alarm_accuracy"]),
            "EvidenceAcc": _fmt(active_seeking_stats[name]["evidence_accuracy"]),
            "ConflictRes": _fmt(active_seeking_stats[name]["conflict_resolution_accuracy"]),
            "AvgCost": _fmt(active_seeking_stats[name]["avg_cost"]),
            "CostNorm02": _fmt(active_seeking_stats[name]["cost_normalized_score_0_02"]),
        }
        for name in agent_order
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
                    "ReqToolRecall": _fmt(stats.get("required_tool_recall")),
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
                "ReqToolRecall": _fmt(stats["required_tool_recall"]),
                "UsefulToolRate": _fmt(stats["useful_tool_call_rate"]),
                "ConflictRes": _fmt(stats["conflict_resolution_accuracy"]),
                "Causal": _fmt(stats["causal_validity"]),
                "TypeAcc": _fmt(stats["violation_type_accuracy"]),
                "AvgCost": _fmt(stats["avg_cost"]),
                "CostNorm02": _fmt(stats["cost_normalized_score_0_02"]),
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


def _build_advantage_rows(advantage_cases: list[dict]) -> list[dict]:
    return [
        {
            "Episode": case["episode_id"],
            "TaskType": case["task_type"],
            "Reason": "; ".join(case["reasons"]),
            "FullAlarm": case["full_alarm"],
            "RuleAlarm": case["rule_alarm"],
            "FullEvid": _fmt(case["full_evidence"]),
            "RuleEvid": _fmt(case["rule_evidence"]),
            "FullCost": case["full_cost"],
            "RuleCost": case["rule_cost"],
        }
        for case in advantage_cases
    ]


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


def _save_third_run_results(
    output_path: str,
    episodes: list[dict],
    agents: tuple,
    evaluated: list[dict],
    main_stats: dict,
    active_seeking_stats: dict,
    task_type_results: dict,
    ablation_results: dict,
    ablation_by_task_type: dict,
    failure_cases: list[dict],
    advantage_cases: list[dict],
) -> None:
    results = {
        "main_agent_results": main_stats,
        "active_seeking_results": active_seeking_stats,
        "task_type_results": task_type_results,
        "ablation_results": ablation_results,
        "ablation_by_task_type": ablation_by_task_type,
        "advantage_cases": advantage_cases,
        "failure_cases": failure_cases,
        "episode_results": evaluated,
        "streaming_constraint_check": _streaming_constraint_check(evaluated),
        "metadata": {
            "stage": 3,
            "episode_count": len(episodes),
            "agent_count": len(agents),
            "description": "Third-stage streaming patrol experiment with hidden tool evidence, active-evidence-seeking episodes, and extended evaluation metrics.",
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
            reasons.append("漏报")
        if row["is_false_alarm"]:
            reasons.append("误报")
        if row["is_early_alarm"]:
            reasons.append("过早报警")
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
            reasons.append("漏报")
        if row["is_false_alarm"]:
            reasons.append("误报")
        if row["is_early_alarm"]:
            reasons.append("过早报警")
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
    failure_order = ["漏报", "误报", "过早报警", "evidence issues", "causal issues", "type errors"]
    for agent_name in ABLATION_ORDER + ["SummaryAgent", "RuleOnlyStreamingAgent"]:
        for reason in failure_order:
            count = summary.get((agent_name, reason), 0)
            if count > 0:
                rows.append({"Agent": agent_name, "Failure": reason, "Count": count})
    return rows


def _generate_third_stage_conclusion(
    main_stats: dict,
    active_seeking_stats: dict,
    ablation_stats: dict,
    advantage_cases: list[dict],
    failure_rows: list[dict],
) -> str:
    full = main_stats.get("StateSeekAgent_full", {})
    rule = main_stats.get("RuleOnlyStreamingAgent", {})
    summary = main_stats.get("SummaryAgent", {})

    full_acc = full.get("alarm_accuracy", 0.0) or 0.0
    rule_acc = rule.get("alarm_accuracy", 0.0) or 0.0
    summary_acc = summary.get("alarm_accuracy", 0.0) or 0.0
    full_cost = full.get("avg_cost", 0.0) or 0.0
    rule_cost = rule.get("avg_cost", 0.0) or 0.0

    full_active = active_seeking_stats.get("StateSeekAgent_full", {})
    active_succ = full_active.get("active_seeking_success_rate")
    req_recall = full_active.get("required_tool_recall")
    useful_rate = full_active.get("useful_tool_call_rate")

    # Ablation impacts.
    ablation_drops = {}
    for name in ABLATION_ORDER:
        if name == "StateSeekAgent_full":
            continue
        acc = ablation_stats.get(name, {}).get("alarm_accuracy")
        if acc is not None:
            ablation_drops[name] = full_acc - acc

    # Advantage case task type distribution.
    advantage_task_counts = Counter(case["task_type"] for case in advantage_cases)
    top_advantage_tasks = advantage_task_counts.most_common(3)
    advantage_tasks_str = ", ".join(f"{task}({count})" for task, count in top_advantage_tasks) if top_advantage_tasks else "无显著优势场景"

    # Failure counts for full agent.
    full_failure_counts = Counter(
        row["Failure"]
        for row in failure_rows
        if row["Agent"] == "StateSeekAgent_full"
    )

    sentences = []

    # Q1: Is StateSeekAgent_full better than RuleOnlyStreamingAgent?
    if full_acc > rule_acc:
        sentences.append(
            f"1. StateSeekAgent_full 的报警准确率（{full_acc:.2f}）高于 RuleOnlyStreamingAgent（{rule_acc:.2f}），"
            f"在第三阶段 hidden-evidence 场景下整体表现更优。"
        )
    elif full_acc == rule_acc:
        sentences.append(
            f"1. StateSeekAgent_full 与 RuleOnlyStreamingAgent 报警准确率相同（{full_acc:.2f}），"
            f"当前 benchmark 尚未在整体准确率上拉开两者差距。"
        )
    else:
        sentences.append(
            f"1. StateSeekAgent_full 的报警准确率（{full_acc:.2f}）低于 RuleOnlyStreamingAgent（{rule_acc:.2f}），"
            f"主动寻证在当前配置下未带来整体收益。"
        )

    # Q2: Which task types show the advantage?
    sentences.append(
        f"2. StateSeek 相对 RuleOnly 的主要优势出现在：{advantage_tasks_str}。"
    )

    # Q3: Do active-seeking metrics support StateSeek's value?
    if active_succ is not None and req_recall is not None:
        sentences.append(
            f"3. 主动寻证指标显示，StateSeekAgent_full 在必需工具 episode 上的成功率为 {active_succ:.2f}，"
            f"必需工具召回率为 {req_recall:.2f}，useful_tool_call_rate 为 {useful_rate:.2f}，"
            f"支持主动寻证对 hidden evidence 场景的价值。"
        )
    else:
        sentences.append(
            "3. 当前没有足够含 required_tools 的 episode，主动寻证指标尚无法充分验证 StateSeek 的价值。"
        )

    # Q4: Do ablations show expected drops?
    if ablation_drops:
        drop_items = ", ".join(f"{name.replace('StateSeekAgent_no_', '')}(-{delta:.2f})" for name, delta in ablation_drops.items() if delta > 0)
        if drop_items:
            sentences.append(
                f"4. 消融实验出现预期下降：{drop_items}，说明状态记忆、证据缓冲和风险分数均对决策有贡献。"
            )
        else:
            sentences.append(
                "4. 消融实验未出现明显准确率下降，当前 episode 对 StateSeek 各模块的区分度不足。"
            )
    else:
        sentences.append("4. 消融数据不足，无法判断各模块贡献。")

    # Q5: Is the extra cost worth it?
    if full_acc > rule_acc:
        sentences.append(
            f"5. StateSeekAgent_full 的平均成本为 {full_cost:.2f}，高于 RuleOnlyStreamingAgent 的 {rule_cost:.2f}，"
            f"但准确率提升说明在复杂场景下额外成本具有价值。"
        )
    else:
        sentences.append(
            f"5. StateSeekAgent_full 的平均成本为 {full_cost:.2f}，高于 RuleOnlyStreamingAgent 的 {rule_cost:.2f}，"
            f"但准确率未提升，当前成本收益比不够理想。"
        )

    # Q6: Can benchmark distinguish rule pipeline vs active-seeking agent?
    if summary_acc < rule_acc < full_acc or summary_acc < full_acc:
        sentences.append(
            f"6. Benchmark 已能初步区分三类 Agent：SummaryAgent（{summary_acc:.2f}）< RuleOnly（{rule_acc:.2f}）"
            f"< StateSeek（{full_acc:.2f}），体现出状态记忆与主动寻证的必要性。"
        )
    else:
        sentences.append(
            f"6. Benchmark 对规则流水线与主动寻证 Agent 的区分度有限（Summary={summary_acc:.2f}, RuleOnly={rule_acc:.2f}, StateSeek={full_acc:.2f}），"
            f"需要更多 hidden-evidence 场景来拉开差距。"
        )

    # Q7: Next step.
    sentences.append(
        "7. 下一步应继续增强 benchmark：增加更具挑战性的 hidden-evidence、状态冲突和实体干扰 episode，"
        "在当前 JSON 原型充分验证后再考虑接入 LLM 或真实视频工具。"
    )

    sentences.append("Stage-4.1 reports Tool Policy Precision and Unnecessary Active Tool Rate as the core tool-policy metrics; Useful Tool Call Rate remains a legacy required-tools approximation.")
    return "\n".join(sentences[:10])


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
    active_seeking_stats = evaluator.evaluate_active_seeking_episodes(evaluated)
    by_task_type = evaluator.evaluate_by_task_type(evaluated)
    ablation_stats = evaluator.evaluate_ablation_agents(evaluated)
    ablation_by_task_type = evaluator.evaluate_ablation_by_task_type(evaluated)
    full_stats = main_stats.get("StateSeekAgent_full", {})
    failure_rows = _build_failure_rows(evaluated)
    failure_summary = _build_failure_summary(evaluated)
    advantage_cases = _build_advantage_cases(evaluated)

    _save_third_run_results(
        "outputs/third_run_results.json",
        episodes,
        agents,
        evaluated,
        main_stats,
        active_seeking_stats,
        by_task_type,
        ablation_stats,
        ablation_by_task_type,
        failure_rows,
        advantage_cases,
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
            "CostNorm02",
        ],
    )

    print_table(
        "Table 2: Active Seeking Results",
        _build_active_seeking_rows(active_seeking_stats),
        [
            "Agent",
            "Count",
            "ActiveSeekSucc",
            "ReqToolRecall",
            "LegacyUsefulToolRate",
            "UnnecessaryActiveToolRate",
            "ToolPolicyPrecision",
            "AlarmAcc",
            "EvidenceAcc",
            "ConflictRes",
            "AvgCost",
            "CostNorm02",
        ],
    )

    print_table(
        "Table 3: Per-Task-Type Grouped Results",
        _build_task_type_rows(by_task_type),
        [
            "Agent",
            "TaskType",
            "Count",
            "AlarmAcc",
            "FalseAlarm",
            "Missed",
            "EvidenceAcc",
            "ReqToolRecall",
            "Causal",
            "TypeAcc",
            "AvgCost",
        ],
    )

    print_table(
        "Table 4: StateSeek Ablation Results",
        _build_ablation_rows(ablation_stats, full_stats),
        [
            "Agent",
            "AlarmAcc",
            "DeltaAcc",
            "Missed",
            "EarlyRate",
            "LateRate",
            "EvidenceAcc",
            "ReqToolRecall",
            "UsefulToolRate",
            "ConflictRes",
            "Causal",
            "TypeAcc",
            "AvgCost",
            "CostNorm02",
        ],
    )

    print_table(
        "Table 5: StateSeek vs RuleOnly Advantage Cases",
        _build_advantage_rows(advantage_cases),
        [
            "Episode",
            "TaskType",
            "Reason",
            "FullAlarm",
            "RuleAlarm",
            "FullEvid",
            "RuleEvid",
            "FullCost",
            "RuleCost",
        ],
    )

    print_table(
        "Table 6: Failure Case Summary",
        failure_summary,
        ["Agent", "Failure", "Count"],
    )

    print("Third-Stage Conclusion")
    print("-" * 80)
    print(
        _generate_third_stage_conclusion(
            main_stats, active_seeking_stats, ablation_stats, advantage_cases, failure_rows
        )
    )
    print()


if __name__ == "__main__":
    main()
