from src.agents.stateseek_agent import StateSeekAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.utils.json_loader import load_episode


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


def test_default_stateseek_equals_full():
    episode = load_episode("data/episodes/seq_error_001.json")
    default = run_agent(StateSeekAgent(), episode)
    full = run_agent(StateSeekAgent(name="StateSeekAgent_full"), episode)

    assert default["alarm"] == full["alarm"]
    assert default["total_tool_cost"] == full["total_tool_cost"]


def test_no_person_state_misses_safety_rule():
    episode = load_episode("data/episodes/safety_rule_001.json")
    agent = StateSeekAgent(use_person_state=False)
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is False


def test_no_device_state_still_works_for_procedure_violations():
    episode = load_episode("data/episodes/seq_error_001.json")
    agent = StateSeekAgent(use_device_state=False)
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True


def test_no_device_state_disables_wrong_object_detection():
    episode = load_episode("data/episodes/wrong_object_001.json")
    agent = StateSeekAgent(use_device_state=False)
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is False


def test_no_evidence_buffer_does_not_use_buffer():
    episode = load_episode("data/episodes/seq_error_001.json")
    agent = StateSeekAgent(use_evidence_buffer=False)
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    memory = result["memory_snapshot"]
    assert memory["evidence_buffer"] == []


def test_no_risk_score_alarms_immediately_with_none_risk():
    episode = load_episode("data/episodes/seq_error_001.json")
    agent = StateSeekAgent(use_risk_score=False)
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["risk_score"] is None


def test_no_risk_score_can_alarm_before_full_on_delayed():
    episode = load_episode("data/episodes/delayed_violation_001.json")
    full = run_agent(StateSeekAgent(name="StateSeekAgent_full"), episode)
    no_risk = run_agent(StateSeekAgent(use_risk_score=False), episode)

    assert full["alarm"]["alarm"] is True
    assert no_risk["alarm"]["alarm"] is True
    assert no_risk["alarm"]["alarm_time"] <= full["alarm"]["alarm_time"]


def test_no_recheck_skips_recheck_actions():
    episode = load_episode("data/episodes/delayed_violation_001.json")
    agent = StateSeekAgent(use_recheck=False)
    result = run_agent(agent, episode)

    recheck_actions = [
        action for action in result["actions"]
        if action["type"] in {"get_recent_history", "detector"}
    ]
    assert len(recheck_actions) == 0
