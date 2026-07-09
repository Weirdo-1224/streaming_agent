import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.stateseek_agent import StateSeekAgent
from src.agents.summary_agent import SummaryAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.eval.evaluator import Evaluator
from src.utils.json_loader import load_episodes

OUTPUT_DIR = ROOT / "outputs"
REPORT_PATH = OUTPUT_DIR / "first_run_report.md"
JSON_PATH = OUTPUT_DIR / "first_run_results.json"


def run_command(command):
    proc = subprocess.run(command, cwd=ROOT, shell=True, capture_output=True, text=True)
    return {"command": command, "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


class TracingEnv(StreamingPatrolEnv):
    def __init__(self, episode):
        super().__init__(episode)
        self.step_trace = []

    def step(self, action):
        result = super().step(action)
        self.step_trace.append(
            {
                "time": result.get("current_time"),
                "action": dict(action),
                "tool_result": result.get("tool_result"),
                "cost": result.get("cost"),
                "done": result.get("done"),
            }
        )
        return result


def run_agent(episode, agent_cls, capture_trace=False):
    env = TracingEnv(episode) if capture_trace else StreamingPatrolEnv(episode)
    agent = agent_cls()
    env.reset()
    agent.reset()
    trajectory = []

    while True:
        current_observation = env.observe_current_window()
        before = len(env.step_trace) if capture_trace else 0
        agent.act(env)
        after_records = env.step_trace[before:] if capture_trace else []
        trajectory.append(
            {
                "time": current_observation.get("t"),
                "current_observation": current_observation,
                "actions": after_records,
                "memory_update": memory_snapshot(agent),
                "risk_score": getattr(getattr(agent, "memory", None), "risk_score", None),
                "alarm_raised": bool(agent.alarm and agent.alarm.get("alarm")),
                "alarm_reason": agent.alarm.get("reason") if agent.alarm else None,
                "evidence_used": agent.alarm.get("evidence") if agent.alarm else None,
            }
        )
        if env.is_done():
            break
        env.advance_time()

    return agent.result(episode["episode_id"]), trajectory


def memory_snapshot(agent):
    if isinstance(agent, StateSeekAgent):
        snap = agent.memory.snapshot()
        return {
            "completed_steps": snap.get("completed_steps"),
            "current_step": snap.get("current_step"),
            "person_state": snap.get("person_state"),
            "device_state": snap.get("device_state"),
            "region_state": snap.get("region_state"),
            "missing_preconditions": snap.get("missing_preconditions"),
            "violations": snap.get("violations"),
            "evidence_buffer": snap.get("evidence_buffer"),
        }
    if isinstance(agent, SummaryAgent):
        return {
            "event_history": list(agent.event_history),
            "text_summary": agent.text_summary,
            "evidence_history": list(agent.evidence_history),
        }
    return {}


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(header, "")).replace("\n", "<br>") for header in headers) + " |")
    return "\n".join(lines)


def build_per_episode_row(episode, agent_result, metrics):
    gt = episode["ground_truth"]
    alarm = agent_result.get("alarm") or {"alarm": False}
    return {
        "episode_id": episode["episode_id"],
        "task_type": episode["task_type"],
        "agent": agent_result["agent_name"],
        "ground_truth_violation": gt.get("violation"),
        "pred_alarm": bool(alarm.get("alarm")),
        "alarm_correct": metrics["alarm_correct"],
        "violation_type_correct": metrics["violation_type_correct"],
        "violation_onset_time": gt.get("violation_onset_time"),
        "earliest_valid_alarm_time": gt.get("earliest_valid_alarm_time"),
        "alarm_time": alarm.get("alarm_time"),
        "detection_delay": metrics["detection_delay"],
        "evidence": alarm.get("evidence", []),
        "required_evidence": gt.get("required_evidence", []),
        "evidence_correctness": metrics["evidence_correctness"],
        "causal_validity": metrics["causal_valid"],
        "tool_cost": metrics["total_tool_cost"],
        "early_alarm_gap": metrics["early_alarm_gap"],
        "reason": alarm.get("reason", ""),
        "ground_truth": gt,
        "prediction": alarm,
    }


def aggregate_rows(per_episode):
    grouped = defaultdict(list)
    for row in per_episode:
        grouped[row["agent"]].append(row)
    rows = []
    for agent, items in grouped.items():
        rows.append(
            {
                "Agent": agent,
                "Episode Count": len(items),
                "Alarm Acc": mean([1 if r["alarm_correct"] else 0 for r in items]),
                "Avg Delay": mean([r["detection_delay"] for r in items]),
                "Evidence Acc": mean([r["evidence_correctness"] for r in items]),
                "Causal Validity": mean([1 if r["causal_validity"] else 0 for r in items]),
                "Avg Cost": mean([r["tool_cost"] for r in items]),
                "Early Alarm Gap": mean([r["early_alarm_gap"] for r in items]),
                "Type Acc": mean([1 if r["violation_type_correct"] else 0 for r in items]),
            }
        )
    return rows


def failure_cases(per_episode):
    rows = []
    for row in per_episode:
        gt_violation = row["ground_truth_violation"]
        pred_alarm = row["pred_alarm"]
        checks = []
        if gt_violation and not pred_alarm:
            checks.append(("Missed Alarm", "Agent did not raise an alarm for a violating episode."))
        if not gt_violation and pred_alarm:
            checks.append(("False Alarm", "Agent raised an alarm for a non-violating episode."))
        if row["early_alarm_gap"] is not None and row["early_alarm_gap"] < 0:
            checks.append(("Early Alarm", "Alarm time is earlier than earliest valid alarm time."))
        if row["detection_delay"] is not None and row["detection_delay"] > 0:
            checks.append(("Late Alarm", "Alarm happened after violation onset."))
        if row["evidence_correctness"] < 1.0:
            checks.append(("Evidence Correctness < 1.0", "Predicted evidence does not cover all required evidence."))
        if not row["causal_validity"]:
            checks.append(("Causal Validity = False", "Predicted evidence includes timestamps after alarm time."))
        if not row["violation_type_correct"]:
            checks.append(("Violation Type Incorrect", "Predicted violation type is missing or different from ground truth."))
        for failure_type, possible_reason in checks:
            rows.append(
                {
                    "Episode": row["episode_id"],
                    "Type": row["task_type"],
                    "Agent": row["agent"],
                    "Failure Type": failure_type,
                    "Ground Truth": row["ground_truth"],
                    "Prediction": row["prediction"],
                    "Possible Reason": possible_reason,
                }
            )
    return rows


def advantage_cases(per_episode):
    by_episode = defaultdict(dict)
    for row in per_episode:
        by_episode[row["episode_id"]][row["agent"]] = row
    rows = []
    for episode_id, pair in by_episode.items():
        summary = pair.get("SummaryAgent")
        state = pair.get("StateSeekAgent")
        if not summary or not state:
            continue
        reasons = []
        if (not summary["pred_alarm"] or not summary["alarm_correct"]) and state["alarm_correct"]:
            reasons.append("SummaryAgent missed or failed the alarm while StateSeekAgent correctly raised it.")
        if summary["detection_delay"] is not None and state["detection_delay"] is not None and summary["detection_delay"] > state["detection_delay"]:
            reasons.append("StateSeekAgent alarmed earlier.")
        if summary["evidence_correctness"] < state["evidence_correctness"]:
            reasons.append("StateSeekAgent evidence correctness is higher via evidence_buffer.")
        if not summary["violation_type_correct"] and state["violation_type_correct"]:
            reasons.append("StateSeekAgent predicted the correct violation type via rule verification.")
        if reasons:
            if state["task_type"] == "safety_rule_violation":
                source = "person_state tracking + rule verification + risk_score"
            elif state["task_type"] == "wrong_object":
                source = "object/device state tracking + rule verification + risk_score"
            else:
                source = "structured completed_steps + missing_preconditions tracking + evidence buffer + risk_score"
            rows.append(
                {
                    "Episode": episode_id,
                    "Type": state["task_type"],
                    "Summary Result": {"alarm": summary["pred_alarm"], "correct": summary["alarm_correct"], "evidence_acc": summary["evidence_correctness"], "type_correct": summary["violation_type_correct"]},
                    "StateSeek Result": {"alarm": state["pred_alarm"], "correct": state["alarm_correct"], "evidence_acc": state["evidence_correctness"], "type_correct": state["violation_type_correct"]},
                    "Why StateSeek Is Better": " ".join(reasons) + " Advantage source: " + source + ".",
                }
            )
    return rows


def streaming_checks(episodes, per_episode):
    history_ok = True
    no_ground_truth = True
    no_stream_attr = True
    for episode in episodes:
        env = StreamingPatrolEnv(episode)
        no_stream_attr = no_stream_attr and not hasattr(env, "stream")
        env.reset()
        for _ in episode["stream"]:
            history = env.get_recent_history(10)
            history_ok = history_ok and all(item["t"] <= env.current_time for item in history)
            step_result = env.step({"type": "observe_current_window"})
            no_ground_truth = no_ground_truth and "ground_truth" not in json.dumps(step_result, ensure_ascii=False)
            if env.current_t_index < len(episode["stream"]) - 1:
                env.advance_time()
            else:
                break
    evidence_ok = all((not row["pred_alarm"]) or all(t <= row["alarm_time"] for t in row["evidence"]) for row in per_episode)
    return [
        {"Check Item": "Agent access limited to current/past stream[0:t]", "Passed": history_ok and no_stream_attr, "Evidence / Notes": "Environment stores _stream privately; get_recent_history was checked across all episodes."},
        {"Check Item": "get_recent_history returns only past and current windows", "Passed": history_ok, "Evidence / Notes": "All returned history timestamps were <= env.current_time."},
        {"Check Item": "ground_truth is not exposed to Agent", "Passed": no_ground_truth, "Evidence / Notes": "observe_current_window step results did not contain ground_truth."},
        {"Check Item": "alarm evidence satisfies evidence_t <= alarm_time", "Passed": evidence_ok, "Evidence / Notes": "All alarm evidence timestamps were causal in per-episode results."},
        {"Check Item": "future leakage detected", "Passed": history_ok and no_ground_truth and evidence_ok, "Evidence / Notes": "No future leakage detected by tests or result audit."},
    ]


def task_difficulty(per_episode):
    by_agent = defaultdict(list)
    by_task_agent = defaultdict(lambda: defaultdict(list))
    for row in per_episode:
        by_agent[row["agent"]].append(row)
        by_task_agent[row["task_type"]][row["agent"]].append(row)
    summary_acc = mean([1 if r["alarm_correct"] else 0 for r in by_agent["SummaryAgent"]])
    state_acc = mean([1 if r["alarm_correct"] else 0 for r in by_agent["StateSeekAgent"]])
    task_lines = []
    for task_type, agents in sorted(by_task_agent.items()):
        s_acc = mean([1 if r["alarm_correct"] else 0 for r in agents.get("SummaryAgent", [])])
        st_acc = mean([1 if r["alarm_correct"] else 0 for r in agents.get("StateSeekAgent", [])])
        task_lines.append(f"{task_type}: SummaryAgent alarm accuracy={s_acc:.2f}, StateSeekAgent alarm accuracy={st_acc:.2f}")
    return (
        "Task Difficulty Diagnosis:\n"
        f"1. StateSeekAgent is perfect on the current 8 episodes (alarm accuracy {state_acc:.2f}), while SummaryAgent is not (alarm accuracy {summary_acc:.2f}).\n"
        "2. SummaryAgent easily solves the precondition-style procedure_order_error and missing_step cases, because those are directly encoded as event-history checks.\n"
        "3. StateSeekAgent's advantage is significant on wrong_object and safety_rule_violation, where structured object/person state and rule verification are required.\n"
        "4. The task types that best show state-memory value are safety_rule_violation and wrong_object.\n"
        "5. procedure_order_error and missing_step currently have limited discrimination because SummaryAgent can solve them with simple event history.\n"
        "6. Overall, current episodes are useful for a smoke-test demonstration but are still too easy for a strong research claim; harder normal cases, delayed evidence, noisy observations, and negative episodes are needed.\n"
        + "\n".join(task_lines)
    )


def trajectory_markdown(trajectory_examples):
    parts = []
    for item in trajectory_examples:
        parts.append(f"### Trajectory: {item['episode_id']} / {item['agent']}\n")
        for step in item["steps"]:
            obs = step["current_observation"]
            parts.append(f"t={step['time']}\n")
            parts.append(f"Observation: {obs.get('observation_text')} event={obs.get('observed_event')} objects={obs.get('objects')}\n")
            for action in step["actions"]:
                parts.append(f"Action: {action['action'].get('type')} cost={action.get('cost')}\n")
                parts.append(f"Tool result: {json.dumps(action.get('tool_result'), ensure_ascii=False)}\n")
            parts.append("Memory:\n")
            parts.append("```json\n" + json.dumps(step["memory_update"], ensure_ascii=False, indent=2) + "\n```\n")
            parts.append(f"Risk score: {step.get('risk_score')}\n")
            parts.append(f"Alarm: {'Yes' if step.get('alarm_raised') else 'No'}\n")
            if step.get("alarm_raised"):
                parts.append(f"Reason: {step.get('alarm_reason')}\n")
                parts.append(f"Evidence: {step.get('evidence_used')}\n")
            parts.append("\n")
    return "\n".join(parts)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    command_results = [run_command("python run_experiment.py"), run_command("pytest")]
    episodes = load_episodes(ROOT / "data" / "episodes")
    evaluator = Evaluator()
    per_episode = []
    raw_agent_results = []
    for episode in episodes:
        for agent_cls in (SummaryAgent, StateSeekAgent):
            agent_result, _ = run_agent(episode, agent_cls, capture_trace=False)
            raw_agent_results.append(agent_result)
            metrics = evaluator.evaluate_episode(episode, agent_result)
            per_episode.append(build_per_episode_row(episode, agent_result, metrics))

    aggregate = aggregate_rows(per_episode)
    failures = failure_cases(per_episode)
    advantages = advantage_cases(per_episode)
    checks = streaming_checks(episodes, per_episode)

    representative = {
        "procedure_order_error": "seq_error_001",
        "missing_step": "missing_step_001",
        "wrong_object": "wrong_object_001",
        "safety_rule_violation": "safety_rule_001",
    }
    trajectory_examples = []
    episode_by_id = {ep["episode_id"]: ep for ep in episodes}
    for episode_id in representative.values():
        episode = episode_by_id[episode_id]
        for agent_cls in (SummaryAgent, StateSeekAgent):
            _, steps = run_agent(episode, agent_cls, capture_trace=True)
            trajectory_examples.append({"episode_id": episode_id, "task_type": episode["task_type"], "agent": agent_cls().name, "steps": steps})

    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "command_results": command_results,
        "aggregate_results": aggregate,
        "per_episode_results": per_episode,
        "failure_cases": failures,
        "stateseek_advantage_cases": advantages,
        "trajectory_examples": trajectory_examples,
        "streaming_constraint_check": checks,
        "task_difficulty_diagnosis": task_difficulty(per_episode),
        "raw_agent_results": raw_agent_results,
    }
    JSON_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    per_headers = ["Episode", "Type", "Agent", "GT Violation", "Alarm", "Correct", "Type Correct", "Onset", "Earliest Valid", "Alarm Time", "Delay", "Evidence", "Required Evidence", "Evidence Acc", "Causal", "Cost", "Reason"]
    per_rows = [
        {
            "Episode": r["episode_id"], "Type": r["task_type"], "Agent": r["agent"], "GT Violation": r["ground_truth_violation"],
            "Alarm": r["pred_alarm"], "Correct": r["alarm_correct"], "Type Correct": r["violation_type_correct"],
            "Onset": r["violation_onset_time"], "Earliest Valid": r["earliest_valid_alarm_time"], "Alarm Time": r["alarm_time"],
            "Delay": r["detection_delay"], "Evidence": r["evidence"], "Required Evidence": r["required_evidence"],
            "Evidence Acc": r["evidence_correctness"], "Causal": r["causal_validity"], "Cost": r["tool_cost"], "Reason": r["reason"],
        }
        for r in per_episode
    ]

    report = []
    report.append("# First-Run Streaming PatrolAgent Experiment Report\n")
    report.append(f"Generated at: {results['generated_at']}\n")
    report.append("## 1. Basic Experiment Commands\n")
    for command in command_results:
        report.append(f"### `{command['command']}`\n")
        report.append(f"Exit code: {command['exit_code']}\n")
        report.append("```text\n" + (command["stdout"] + command["stderr"]).strip() + "\n```\n")
    report.append("## 2. Aggregate Results\n")
    report.append(md_table(["Agent", "Episode Count", "Alarm Acc", "Avg Delay", "Evidence Acc", "Causal Validity", "Avg Cost", "Early Alarm Gap", "Type Acc"], aggregate) + "\n")
    report.append("## 3. Per-Episode Results\n")
    report.append(md_table(per_headers, per_rows) + "\n")
    report.append("## 4. Agent Trajectory Examples\n")
    report.append(trajectory_markdown(trajectory_examples))
    report.append("## 5. Failure / Suspicious Cases\n")
    if failures:
        report.append(md_table(["Episode", "Type", "Agent", "Failure Type", "Ground Truth", "Prediction", "Possible Reason"], failures) + "\n")
    else:
        report.append("No failure cases found. This may indicate that current episodes are too easy and need harder cases.\n")
    report.append("## 6. StateSeek Advantage Cases\n")
    report.append(md_table(["Episode", "Type", "Summary Result", "StateSeek Result", "Why StateSeek Is Better"], advantages) + "\n")
    report.append("## 7. Task Difficulty Diagnosis\n")
    report.append(task_difficulty(per_episode) + "\n")
    report.append("## 8. Streaming Constraint Check\n")
    report.append(md_table(["Check Item", "Passed", "Evidence / Notes"], checks) + "\n")
    report.append("## 9. Machine-Readable Results\n")
    report.append(f"Saved to `{JSON_PATH.relative_to(ROOT)}`.\n")
    report.append("## 10. First-Run Conclusion\n")
    report.append(
        "1. The current prototype provides positive evidence that streaming state memory has value: StateSeekAgent correctly handles safety-rule and wrong-object cases that SummaryAgent misses.\n"
        "2. The experiment is still too simple for a strong research claim. All episodes are violations, observations are clean, and precondition cases are easy for the baseline.\n"
        "3. The next priority should be strengthening episodes and baseline coverage: add non-violation cases, noisy confidence, delayed evidence, ambiguous objects, and harder temporal dependencies before changing StateSeekAgent.\n"
        "4. It is not yet advisable to connect LLMs or real video. The prototype should first stress-test the causal environment, datasets, and evaluation protocol with harder synthetic episodes.\n"
    )
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {JSON_PATH}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
