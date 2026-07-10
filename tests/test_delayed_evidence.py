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


def test_stateseek_full_does_not_alarm_before_earliest_valid_on_delayed_evidence():
    episodes = load_episodes("data/episodes")
    delayed_evidence_episodes = [
        ep for ep in episodes if ep["task_type"] == "delayed_evidence_episode"
    ]
    assert len(delayed_evidence_episodes) > 0

    for episode in delayed_evidence_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        if result["alarm"]["alarm"]:
            assert (
                result["alarm"]["alarm_time"]
                >= episode["ground_truth"]["earliest_valid_alarm_time"]
            ), (
                f"StateSeekAgent_full alarmed too early on {episode['episode_id']}: "
                f"alarm_time={result['alarm']['alarm_time']}, "
                f"earliest_valid={episode['ground_truth']['earliest_valid_alarm_time']}"
            )


def test_stateseek_full_alarms_after_evidence_available_on_delayed_evidence():
    episodes = load_episodes("data/episodes")
    delayed_evidence_episodes = [
        ep for ep in episodes if ep["task_type"] == "delayed_evidence_episode"
    ]

    for episode in delayed_evidence_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is True, (
            f"StateSeekAgent_full did not alarm on {episode['episode_id']}"
        )
        assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]


def test_stateseek_full_calls_required_tools_on_delayed_evidence():
    episodes = load_episodes("data/episodes")
    delayed_evidence_episodes = [
        ep for ep in episodes if ep["task_type"] == "delayed_evidence_episode"
    ]

    for episode in delayed_evidence_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        action_types = {action.get("type") for action in result["actions"]}
        required_tools = set(episode["ground_truth"].get("required_tools", []))
        if required_tools:
            assert not required_tools.isdisjoint(action_types), (
                f"StateSeekAgent_full did not call any required tool {required_tools} on "
                f"{episode['episode_id']}"
            )
