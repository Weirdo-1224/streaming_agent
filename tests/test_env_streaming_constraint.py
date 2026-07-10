from src.agents.rule_only_agent import RuleOnlyStreamingAgent
from src.agents.stateseek_agent import StateSeekAgent
from src.agents.summary_agent import SummaryAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.eval.evaluator import Evaluator
from src.utils.json_loader import load_episodes


def sample_episode():
    return {
        "episode_id": "sample",
        "task_type": "procedure_order_error",
        "procedure": ["start", "middle", "finish"],
        "rules": [
            {
                "rule_id": "R1",
                "type": "precondition",
                "description": "finish requires middle.",
                "trigger_event": "finish",
                "required_preconditions": ["middle"],
                "target_object": "device_A",
                "severity": "high",
            }
        ],
        "stream": [
            {"t": 0, "observation_text": "start", "observed_event": "start", "objects": [], "person_state": {}, "device_state": {}, "region_state": {}, "confidence": 0.9},
            {"t": 1, "observation_text": "finish", "observed_event": "finish", "objects": [], "person_state": {}, "device_state": {}, "region_state": {}, "confidence": 0.9},
            {"t": 2, "observation_text": "future", "observed_event": "future", "objects": [], "person_state": {}, "device_state": {}, "region_state": {}, "confidence": 0.9},
        ],
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1,
            "required_evidence": [0, 1],
            "reason": "finish before middle",
        },
        "tool_costs": {
            "observe_current_window": 1,
            "get_recent_history": 2,
            "query_procedure": 1,
            "query_rule": 1,
            "detector": 2,
            "raise_alarm": 1,
        },
    }


def sample_episode_with_hidden():
    return {
        "episode_id": "hidden_sample",
        "task_type": "partial_observation_violation",
        "procedure": ["start", "finish"],
        "rules": [],
        "stream": [
            {
                "t": 0,
                "observation_text": "start",
                "observed_event": "start",
                "objects": [],
                "person_state": {},
                "device_state": {},
                "region_state": {},
                "confidence": 0.9,
                "hidden_tool_results": {
                    "detector": {"available": True, "result": "start"},
                    "zoom": {"available": True, "finding": "start_view"},
                    "sensor": {"available": True, "reading": {"voltage": "off"}},
                },
            },
            {
                "t": 1,
                "observation_text": "finish",
                "observed_event": "finish",
                "objects": [],
                "person_state": {},
                "device_state": {},
                "region_state": {},
                "confidence": 0.9,
                "hidden_tool_results": {
                    "history": {"note": "history-only result"},
                },
            },
        ],
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1,
            "required_evidence": [0, 1],
        },
        "tool_costs": {
            "observe_current_window": 1,
            "get_recent_history": 2,
            "query_procedure": 1,
            "query_rule": 1,
            "detector": 3,
            "zoom_region": 3,
            "query_sensor": 3,
            "raise_alarm": 1,
            "continue": 0,
        },
    }


def test_current_window_and_history_never_include_future():
    env = StreamingPatrolEnv(sample_episode())
    env.reset()

    assert env.observe_current_window()["t"] == 0
    assert [item["t"] for item in env.get_recent_history(10)] == [0]

    env.advance_time()
    history = env.get_recent_history(10)

    assert [item["t"] for item in history] == [0, 1]
    assert all(item["t"] <= env.current_time for item in history)


def test_get_recent_history_never_returns_future_windows():
    env = StreamingPatrolEnv(sample_episode())
    env.reset()

    for _ in range(len(sample_episode()["stream"])):
        history = env.get_recent_history(10)
        assert all(item["t"] <= env.current_time for item in history)
        if env.current_t_index < len(sample_episode()["stream"]) - 1:
            env.advance_time()


def test_step_never_returns_ground_truth():
    env = StreamingPatrolEnv(sample_episode())
    env.reset()

    result = env.step({"type": "observe_current_window"})

    assert "ground_truth" not in str(result)
    assert result["observation"]["t"] == 0


def test_env_does_not_expose_public_stream_attribute():
    env = StreamingPatrolEnv(sample_episode())

    assert not hasattr(env, "stream")


def test_observe_current_window_never_returns_hidden_tool_results_or_ground_truth():
    env = StreamingPatrolEnv(sample_episode_with_hidden())
    env.reset()

    for _ in range(len(sample_episode_with_hidden()["stream"])):
        obs = env.observe_current_window()
        assert "hidden_tool_results" not in obs
        assert "ground_truth" not in obs
        if env.current_t_index < len(sample_episode_with_hidden()["stream"]) - 1:
            env.advance_time()


def test_step_observe_never_returns_hidden_tool_results_or_ground_truth():
    env = StreamingPatrolEnv(sample_episode_with_hidden())
    env.reset()

    result = env.step({"type": "observe_current_window"})
    obs = result["tool_result"]
    assert "hidden_tool_results" not in obs
    assert "ground_truth" not in obs


def _run_agent(agent, episode):
    env = StreamingPatrolEnv(episode)
    env.reset()
    agent.reset()
    while True:
        agent.act(env)
        if env.is_done():
            break
        env.advance_time()
    return agent.result(episode["episode_id"])


def test_no_agent_accesses_future_stream():
    episodes = load_episodes("data/episodes")
    evaluator = Evaluator()
    agents = (
        SummaryAgent(),
        StateSeekAgent(name="StateSeekAgent_full"),
        RuleOnlyStreamingAgent(),
        StateSeekAgent(name="StateSeekAgent_no_person_state", use_person_state=False),
        StateSeekAgent(name="StateSeekAgent_no_device_state", use_device_state=False),
        StateSeekAgent(name="StateSeekAgent_no_evidence_buffer", use_evidence_buffer=False),
        StateSeekAgent(name="StateSeekAgent_no_risk_score", use_risk_score=False),
        StateSeekAgent(name="StateSeekAgent_no_recheck", use_recheck=False),
    )

    for episode in episodes:
        for agent in agents:
            result = _run_agent(agent, episode)
            metrics = evaluator.evaluate_episode(episode, result)
            assert metrics["causal_valid"] is True, (
                f"{agent.name} on {episode['episode_id']} has evidence after alarm time"
            )
            assert "ground_truth" not in str(result), (
                f"{agent.name} on {episode['episode_id']} may have accessed ground truth"
            )


def test_all_agents_satisfy_streaming_constraint_on_stage3_episodes():
    episodes = load_episodes("data/episodes")
    stage3_task_types = {
        "partial_observation_violation",
        "conflicting_state_episode",
        "delayed_evidence_episode",
        "distractor_rule_episode",
        "active_recheck_required",
    }
    stage3_episodes = [ep for ep in episodes if ep["task_type"] in stage3_task_types]
    assert len(stage3_episodes) >= 10

    evaluator = Evaluator()
    agents = (
        SummaryAgent(),
        StateSeekAgent(name="StateSeekAgent_full"),
        RuleOnlyStreamingAgent(),
        StateSeekAgent(name="StateSeekAgent_no_person_state", use_person_state=False),
        StateSeekAgent(name="StateSeekAgent_no_device_state", use_device_state=False),
        StateSeekAgent(name="StateSeekAgent_no_evidence_buffer", use_evidence_buffer=False),
        StateSeekAgent(name="StateSeekAgent_no_risk_score", use_risk_score=False),
        StateSeekAgent(name="StateSeekAgent_no_recheck", use_recheck=False),
    )

    for episode in stage3_episodes:
        for agent in agents:
            result = _run_agent(agent, episode)
            metrics = evaluator.evaluate_episode(episode, result)
            assert metrics["causal_valid"] is True, (
                f"{agent.name} on {episode['episode_id']} violates streaming constraint"
            )
