from copy import deepcopy

from src.env.action import (
    CONTINUE,
    DETECTOR,
    GET_RECENT_HISTORY,
    OBSERVE_CURRENT_WINDOW,
    QUERY_PROCEDURE,
    QUERY_RULE,
    QUERY_RULE_DETAIL,
    QUERY_SENSOR,
    RAISE_ALARM,
    ZOOM_REGION,
    validate_action,
)
from src.env.observation import sanitize_observation


DEFAULT_TOOL_COSTS = {
    OBSERVE_CURRENT_WINDOW: 1,
    GET_RECENT_HISTORY: 2,
    QUERY_PROCEDURE: 1,
    QUERY_RULE: 1,
    QUERY_RULE_DETAIL: 2,
    DETECTOR: 3,
    ZOOM_REGION: 3,
    QUERY_SENSOR: 3,
    RAISE_ALARM: 1,
    CONTINUE: 0,
}


class StreamingPatrolEnv:
    """Strict online environment: agents can only access current and past windows."""

    def __init__(self, episode: dict):
        self.episode_id = episode["episode_id"]
        self.task_type = episode["task_type"]
        self._procedure = deepcopy(episode.get("procedure", []))
        self._rules = deepcopy(episode.get("rules", []))
        self._stream = deepcopy(episode.get("stream", []))
        provided_costs = deepcopy(episode.get("tool_costs", {}))
        self._tool_costs = {**DEFAULT_TOOL_COSTS, **provided_costs}
        self.current_t_index = 0
        self._alarm = None
        self._done = False

    @property
    def current_time(self) -> int:
        if not self._stream:
            return -1
        return self._stream[self.current_t_index]["t"]

    def _current_raw_window(self) -> dict:
        return self._stream[self.current_t_index]

    def reset(self) -> dict:
        self.current_t_index = 0
        self._alarm = None
        self._done = False
        return self.observe_current_window()

    def observe_current_window(self) -> dict:
        return sanitize_observation(self._current_raw_window())

    def get_recent_history(self, k: int) -> list[dict]:
        start = max(0, self.current_t_index - max(0, int(k)) + 1)
        return [
            sanitize_observation(item, include_history=True)
            for item in self._stream[start : self.current_t_index + 1]
        ]

    def query_procedure(self) -> list[str]:
        return deepcopy(self._procedure)

    def query_rule(self, rule_id: str | None = None) -> list[dict] | dict:
        if rule_id is None:
            return deepcopy(self._rules)
        for rule in self._rules:
            if rule.get("rule_id") == rule_id:
                return deepcopy(rule)
        return {}

    def query_rule_detail(self, rule_id: str) -> dict:
        """Return static rule details only; never leak hidden sensor/detector data."""
        return self.query_rule(rule_id)

    def raise_alarm(self, reason: str, evidence: list[int], **extra) -> dict:
        self._alarm = {
            "alarm": True,
            "alarm_time": self.current_time,
            "reason": reason,
            "evidence": sorted(set(int(t) for t in evidence)),
        }
        self._alarm.update(extra)
        return deepcopy(self._alarm)

    def _hidden_tool_result(self, key: str):
        """Return a hidden tool result for the current window, if available."""
        hidden = self._current_raw_window().get("hidden_tool_results", {})
        return deepcopy(hidden.get(key, {"available": False}))

    def detector(self, detector_name: str = "recognize_action") -> dict:
        """Return hidden detector evidence for the current window, if available."""
        return self._hidden_tool_result("detector")

    def zoom_region(self, target: str) -> dict:
        """Return hidden zoom-region evidence for the current window, if available."""
        return self._hidden_tool_result("zoom")

    def query_sensor(self, device_id: str) -> dict:
        """Return hidden sensor evidence for the current window, if available."""
        return self._hidden_tool_result("sensor")

    def step(self, action: dict) -> dict:
        validate_action(action)
        action_type = action["type"]
        tool_result = None
        observation = None

        if action_type == OBSERVE_CURRENT_WINDOW:
            observation = self.observe_current_window()
            tool_result = observation
        elif action_type == GET_RECENT_HISTORY:
            tool_result = self.get_recent_history(action.get("k", 3))
        elif action_type == QUERY_PROCEDURE:
            tool_result = self.query_procedure()
        elif action_type == QUERY_RULE:
            tool_result = self.query_rule(action.get("rule_id"))
        elif action_type == QUERY_RULE_DETAIL:
            tool_result = self.query_rule_detail(action["rule_id"])
        elif action_type == DETECTOR:
            tool_result = self.detector(action.get("detector_name", "recognize_action"))
        elif action_type == ZOOM_REGION:
            tool_result = self.zoom_region(action["target"])
        elif action_type == QUERY_SENSOR:
            tool_result = self.query_sensor(action["device_id"])
        elif action_type == RAISE_ALARM:
            tool_result = self.raise_alarm(
                action.get("reason", ""),
                action.get("evidence", []),
                violation_type=action.get("violation_type"),
                missing_preconditions=action.get("missing_preconditions", []),
                risk_score=action.get("risk_score", 0.0),
                violated_rule=action.get("violated_rule"),
            )
        elif action_type == CONTINUE:
            tool_result = {"continue": True}

        if action_type in {CONTINUE, RAISE_ALARM} and self.current_t_index >= len(self._stream) - 1:
            self._done = True

        return {
            "observation": observation,
            "tool_result": tool_result,
            "cost": self._tool_costs.get(action_type, 0),
            "current_time": self.current_time,
            "done": self.is_done(),
        }

    def is_done(self) -> bool:
        return self._done or self._alarm is not None

    def advance_time(self) -> None:
        if self.current_t_index < len(self._stream) - 1:
            self.current_t_index += 1
