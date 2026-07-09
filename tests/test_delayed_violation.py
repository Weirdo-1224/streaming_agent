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


def test_stateseek_full_does_not_alarm_before_earliest_valid():
    episodes = load_episodes("data/episodes")
    delayed_episodes = [ep for ep in episodes if ep["task_type"] == "delayed_violation"]
    assert len(delayed_episodes) > 0

    for episode in delayed_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is True
        assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]


def test_rule_only_alarms_after_confirmation_on_delayed():
    episodes = load_episodes("data/episodes")
    delayed_episodes = [ep for ep in episodes if ep["task_type"] == "delayed_violation"]

    for episode in delayed_episodes:
        agent = RuleOnlyStreamingAgent()
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is True
        assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]
