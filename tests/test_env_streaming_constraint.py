from src.env.streaming_patrol_env import StreamingPatrolEnv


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


def test_current_window_and_history_never_include_future():
    env = StreamingPatrolEnv(sample_episode())
    env.reset()

    assert env.observe_current_window()["t"] == 0
    assert [item["t"] for item in env.get_recent_history(10)] == [0]

    env.advance_time()
    history = env.get_recent_history(10)

    assert [item["t"] for item in history] == [0, 1]
    assert all(item["t"] <= env.current_time for item in history)


def test_step_never_returns_ground_truth():
    env = StreamingPatrolEnv(sample_episode())
    env.reset()

    result = env.step({"type": "observe_current_window"})

    assert "ground_truth" not in str(result)
    assert result["observation"]["t"] == 0


def test_env_does_not_expose_public_stream_attribute():
    env = StreamingPatrolEnv(sample_episode())

    assert not hasattr(env, "stream")
