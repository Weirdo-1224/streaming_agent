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


def test_stateseek_full_performs_recheck_on_ambiguous_low_confidence():
    episodes = load_episodes("data/episodes")
    ambiguous_episodes = [
        ep for ep in episodes
        if ep["task_type"] in {"low_confidence_ambiguous", "delayed_violation"}
    ]
    assert len(ambiguous_episodes) > 0

    for episode in ambiguous_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)

        # Agent must not alarm before the confirmation time.
        assert result["alarm"]["alarm"] is True
        assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]

        # Agent should have performed at least one recheck action.
        recheck_actions = [
            action for action in result["actions"]
            if action["type"] in {"get_recent_history", "detector"}
        ]
        assert len(recheck_actions) > 0, (
            f"StateSeekAgent_full should recheck on ambiguous episode {episode['episode_id']}"
        )


def test_stateseek_full_alarms_at_confirmation_time():
    episodes = load_episodes("data/episodes")
    ambiguous_episodes = [ep for ep in episodes if ep["task_type"] == "low_confidence_ambiguous"]
    assert len(ambiguous_episodes) > 0

    for episode in ambiguous_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)

        assert result["alarm"]["alarm"] is True
        assert result["alarm"]["alarm_time"] == episode["ground_truth"]["earliest_valid_alarm_time"]
