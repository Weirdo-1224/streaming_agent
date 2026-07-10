from src.agents.stateseek_agent import StateSeekAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.utils.json_loader import load_episodes


def run_agent(agent, episode):
    env = StreamingPatrolEnv(episode)
    env.reset()
    agent.reset()
    while True:
        agent.act(env)
        if env.is_done():
            break
        env.advance_time()
    return agent.result(episode["episode_id"])


def test_stateseek_full_calls_detector_or_sensor_on_conflict_episodes():
    episodes = load_episodes("data/episodes")
    conflict_episodes = [
        ep for ep in episodes if ep["task_type"] == "conflicting_state_episode"
    ]
    assert len(conflict_episodes) > 0

    for episode in conflict_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        action_types = {action.get("type") for action in result["actions"]}
        assert "detector" in action_types or "query_sensor" in action_types, (
            f"StateSeekAgent_full did not call detector or query_sensor on "
            f"{episode['episode_id']}"
        )


def test_stateseek_full_judges_conflicting_state_episodes_correctly():
    episodes = load_episodes("data/episodes")
    conflict_episodes = [
        ep for ep in episodes if ep["task_type"] == "conflicting_state_episode"
    ]

    for episode in conflict_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] == episode["ground_truth"]["violation"], (
            f"StateSeekAgent_full incorrect alarm on {episode['episode_id']}: "
            f"expected {episode['ground_truth']['violation']}, got {result['alarm']['alarm']}"
        )


def test_stateseek_full_resolves_conflict_with_sensor_or_detector_evidence():
    episodes = load_episodes("data/episodes")
    conflict_episodes = [
        ep for ep in episodes if ep["task_type"] == "conflicting_state_episode"
    ]

    for episode in conflict_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        if result["alarm"]["alarm"]:
            alarm_time = result["alarm"]["alarm_time"]
            for evidence_t in result["alarm"].get("evidence", []):
                assert evidence_t <= alarm_time, (
                    f"evidence_t {evidence_t} after alarm_time {alarm_time} on "
                    f"{episode['episode_id']}"
                )
