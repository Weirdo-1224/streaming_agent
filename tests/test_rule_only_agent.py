from src.agents.rule_only_agent import RuleOnlyStreamingAgent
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


def test_rule_only_catches_procedure_order_error():
    episode = load_episode("data/episodes/seq_error_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "procedure_order_error"


def test_rule_only_catches_safety_rule_violation():
    episode = load_episode("data/episodes/safety_rule_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "safety_rule_violation"


def test_rule_only_catches_wrong_object():
    episode = load_episode("data/episodes/wrong_object_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "wrong_object"


def test_rule_only_catches_missing_step():
    episode = load_episode("data/episodes/missing_step_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["violation_type"] == "missing_step"


def test_rule_only_no_risk_score_and_no_recheck():
    episode = load_episode("data/episodes/seq_error_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["risk_score"] is None
    recheck_actions = [
        action for action in result["actions"]
        if action["type"] in {"get_recent_history", "detector"}
    ]
    assert len(recheck_actions) == 0


def test_rule_only_does_not_alarm_on_normal():
    episode = load_episode("data/episodes/normal_no_violation_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is False


def test_rule_only_handles_delayed_violation_without_premature_alarm():
    episode = load_episode("data/episodes/delayed_violation_001.json")
    agent = RuleOnlyStreamingAgent()
    result = run_agent(agent, episode)

    assert result["alarm"]["alarm"] is True
    assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]
