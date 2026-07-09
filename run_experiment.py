from src.agents.stateseek_agent import StateSeekAgent
from src.agents.summary_agent import SummaryAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.eval.evaluator import Evaluator
from src.utils.json_loader import load_episodes
from src.utils.pretty_print import print_table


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


def main() -> None:
    episodes = load_episodes("data/episodes")
    evaluator = Evaluator()
    evaluated = []

    for episode in episodes:
        for agent in (SummaryAgent(), StateSeekAgent()):
            result = run_agent_on_episode(agent, episode)
            evaluated.append(evaluator.evaluate_episode(episode, result))

    per_episode_rows = [
        {
            "Episode": row["episode_id"],
            "Agent": row["agent_name"],
            "Alarm": row["alarm"],
            "Correct": row["alarm_correct"],
            "Delay": row["detection_delay"],
            "Evidence": f"{row['evidence_correctness']:.2f}",
            "Causal": row["causal_valid"],
            "Cost": row["total_tool_cost"],
            "EarlyGap": row["early_alarm_gap"],
            "TypeOK": row["violation_type_correct"],
        }
        for row in evaluated
    ]
    print_table(
        "Per-Episode Results",
        per_episode_rows,
        ["Episode", "Agent", "Alarm", "Correct", "Delay", "Evidence", "Causal", "Cost", "EarlyGap", "TypeOK"],
    )

    aggregate = evaluator.evaluate_all(evaluated)
    aggregate_rows = [
        {
            "Agent": agent_name,
            "AlarmAcc": f"{stats['alarm_accuracy']:.2f}",
            "AvgDelay": f"{stats['avg_delay']:.2f}" if stats["avg_delay"] is not None else "",
            "EvidenceAcc": f"{stats['evidence_accuracy']:.2f}",
            "CausalValidity": f"{stats['causal_validity']:.2f}",
            "AvgCost": f"{stats['avg_cost']:.2f}",
            "TypeAcc": f"{stats['violation_type_accuracy']:.2f}",
        }
        for agent_name, stats in aggregate.items()
    ]
    print_table(
        "Aggregate Results",
        aggregate_rows,
        ["Agent", "AlarmAcc", "AvgDelay", "EvidenceAcc", "CausalValidity", "AvgCost", "TypeAcc"],
    )


if __name__ == "__main__":
    main()
