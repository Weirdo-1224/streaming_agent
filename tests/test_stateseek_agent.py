from src.agents.stateseek_agent import StateSeekAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.utils.json_loader import load_episode


def run_agent(episode):
    env = StreamingPatrolEnv(episode)
    agent = StateSeekAgent()
    env.reset()
    agent.reset()
    while not env.is_done() and agent.alarm is None:
        agent.act(env)
        if not env.is_done():
            env.advance_time()
    return agent.result(episode["episode_id"])


def test_stateseek_detects_procedure_order_error():
    episode = load_episode("data/episodes/seq_error_001.json")

    result = run_agent(episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "procedure_order_error"
    assert result["alarm"]["alarm_time"] == 2
    assert "verify_power_off" in result["alarm"]["missing_preconditions"]


def test_stateseek_detects_safety_rule_violation():
    episode = load_episode("data/episodes/safety_rule_001.json")

    result = run_agent(episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "safety_rule_violation"
    assert result["alarm"]["alarm_time"] == 1
    assert "violated_rule" in result["alarm"]
