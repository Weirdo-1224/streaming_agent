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


def test_stateseek_full_calls_detector_or_zoom_in_active_recheck_required():
    episodes = load_episodes("data/episodes")
    active_recheck_episodes = [
        ep for ep in episodes if ep["task_type"] == "active_recheck_required"
    ]
    assert len(active_recheck_episodes) > 0

    for episode in active_recheck_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        action_types = {action.get("type") for action in result["actions"]}
        assert "detector" in action_types or "zoom_region" in action_types, (
            f"StateSeekAgent_full did not call detector or zoom_region on "
            f"{episode['episode_id']}"
        )


def test_stateseek_full_calls_required_tools_on_partial_observation():
    episodes = load_episodes("data/episodes")
    partial_obs_episodes = [
        ep for ep in episodes if ep["task_type"] == "partial_observation_violation"
    ]
    assert len(partial_obs_episodes) > 0

    for episode in partial_obs_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        action_types = {action.get("type") for action in result["actions"]}
        required_tools = set(episode["ground_truth"].get("required_tools", []))
        assert not required_tools.isdisjoint(action_types), (
            f"StateSeekAgent_full did not call any required tool {required_tools} on "
            f"{episode['episode_id']}"
        )


def test_stateseek_full_alarms_correctly_on_active_recheck_required():
    episodes = load_episodes("data/episodes")
    active_recheck_episodes = [
        ep for ep in episodes if ep["task_type"] == "active_recheck_required"
    ]

    for episode in active_recheck_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is True, (
            f"StateSeekAgent_full did not alarm on {episode['episode_id']}"
        )
        assert result["alarm"]["alarm_time"] >= episode["ground_truth"]["earliest_valid_alarm_time"]


def test_stateseek_full_evidence_timestamps_are_causal():
    episodes = load_episodes("data/episodes")
    active_recheck_episodes = [
        ep for ep in episodes if ep["task_type"] == "active_recheck_required"
    ]

    for episode in active_recheck_episodes:
        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        if result["alarm"]["alarm"]:
            alarm_time = result["alarm"]["alarm_time"]
            for evidence_t in result["alarm"].get("evidence", []):
                assert evidence_t <= alarm_time, (
                    f"evidence_t {evidence_t} after alarm_time {alarm_time} on "
                    f"{episode['episode_id']}"
                )


def test_tool_confirmed_violations_use_three_rule_derivable_mechanisms():
    episodes = load_episodes("data/episodes")
    tool_confirmed = [
        episode
        for episode in episodes
        if episode["task_type"] == "tool_confirms_violation"
    ]

    assert len(tool_confirmed) == 4
    assert {"procedure_order_error", "safety_rule_violation", "wrong_object"} <= {
        episode["ground_truth"]["violation_type"] for episode in tool_confirmed
    }

    for episode in tool_confirmed:
        assert episode["rules"], episode["episode_id"]
        hidden_results = episode["stream"][1]["hidden_tool_results"].values()
        assert all(result.get("finding") != "violation" for result in hidden_results)

        agent = StateSeekAgent(name="StateSeekAgent_full")
        result = run_agent(agent, episode)
        assert result["alarm"]["alarm"] is True, episode["episode_id"]
        assert result["alarm"]["violated_rule"], episode["episode_id"]


def test_structured_sensor_result_updates_state_before_safety_rule_evaluation():
    agent = StateSeekAgent(name="StateSeekAgent_full")
    agent.reset()
    observation = {
        "t": 1,
        "observed_event": "operate_device",
        "person_state": {"person_1": {"region": "work_area", "gloves": "on"}},
        "device_state": {"device_A": {"status": "idle"}},
        "region_state": {},
    }
    agent.memory.add_observation(observation)
    agent._integrate_sensor(
        1,
        {
            "available": True,
            "confidence": 0.95,
            "result": {
                "person_state": {
                    "person_1": {"region": "high_voltage_area", "gloves": "off"}
                }
            },
        },
    )

    _, issues, _, _, _ = agent._evaluate(
        observation,
        [{"rule_id": "R_PPE", "type": "safety", "target_region": "high_voltage_area", "required_ppe": ["gloves"]}],
    )

    assert issues[0]["rule_id"] == "R_PPE"