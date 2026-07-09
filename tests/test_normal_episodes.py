from src.agents.rule_only_agent import RuleOnlyStreamingAgent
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


def test_stateseek_full_does_not_alarm_on_normal_no_violation():
    episodes = load_episodes("data/episodes")
    normal_episodes = [ep for ep in episodes if ep["task_type"] == "normal_no_violation"]
    assert len(normal_episodes) > 0

    for episode in normal_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is False, (
            f"StateSeekAgent_full should not alarm on {episode['episode_id']}"
        )


def test_rule_only_does_not_alarm_on_normal_or_noisy():
    episodes = load_episodes("data/episodes")
    normal_episodes = [
        ep for ep in episodes if ep["task_type"] in {"normal_no_violation", "noisy_normal"}
    ]
    assert len(normal_episodes) > 0

    for episode in normal_episodes:
        agent = RuleOnlyStreamingAgent()
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is False, (
            f"RuleOnlyStreamingAgent should not alarm on {episode['episode_id']}"
        )
