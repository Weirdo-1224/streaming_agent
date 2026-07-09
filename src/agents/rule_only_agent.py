from src.agents.base_agent import BaseAgent
from src.env.action import CONTINUE, OBSERVE_CURRENT_WINDOW, QUERY_RULE, RAISE_ALARM

CONFIDENCE_THRESHOLD = 0.6


class RuleOnlyStreamingAgent(BaseAgent):
    """Pure rule-pipeline baseline with no risk score or active recheck."""

    def __init__(self):
        super().__init__("RuleOnlyStreamingAgent")
        self.completed_steps = []
        self.current_step = None
        self.person_state = {}
        self.device_state = {}
        self.region_state = {}
        self.observed_times = []

    def reset(self):
        self.tool_cost = 0
        self.actions = []
        self.alarm = None
        self.completed_steps = []
        self.current_step = None
        self.person_state = {}
        self.device_state = {}
        self.region_state = {}
        self.observed_times = []

    def _update_state(self, observation: dict) -> None:
        event = observation.get("observed_event")
        self.current_step = event
        if event and event not in self.completed_steps:
            self.completed_steps.append(event)
        self.person_state.update(observation.get("person_state", {}))
        self.device_state.update(observation.get("device_state", {}))
        self.region_state.update(observation.get("region_state", {}))
        t = observation.get("t")
        if t is not None:
            self.observed_times.append(t)

    def _is_uncertain(self, observation: dict) -> bool:
        if observation.get("ambiguous", False):
            return True
        if observation.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
            return True
        return False

    def _check_precondition_rules(self, event: str, rules: list[dict]) -> dict | None:
        for rule in rules:
            if rule.get("type") != "precondition":
                continue
            if rule.get("trigger_event") != event:
                continue
            required = rule.get("required_preconditions", [])
            missing = [step for step in required if step not in self.completed_steps[:-1]]
            if missing:
                return {
                    "rule_id": rule.get("rule_id"),
                    "violation_type": rule.get("violation_type", "procedure_order_error"),
                    "reason": f"{event} missing preconditions: {', '.join(missing)}",
                    "missing_preconditions": missing,
                }
        return None

    def _check_safety_rules(self, observation: dict, rules: list[dict]) -> dict | None:
        for rule in rules:
            if rule.get("type") != "safety":
                continue
            region = rule.get("target_region")
            required_ppe = rule.get("required_ppe", [])
            for person_id, state in observation.get("person_state", {}).items():
                if state.get("region") != region:
                    continue
                missing = [ppe for ppe in required_ppe if state.get(ppe) != "on"]
                if missing:
                    return {
                        "rule_id": rule.get("rule_id"),
                        "violation_type": rule.get("violation_type", "safety_rule_violation"),
                        "reason": f"{person_id} entered {region} without {', '.join(missing)}",
                        "missing_preconditions": [],
                    }
        return None

    def _check_object_rules(self, observation: dict, rules: list[dict]) -> dict | None:
        event = observation.get("observed_event")
        objects = observation.get("objects", [])
        for rule in rules:
            if rule.get("type") != "object_match":
                continue
            if rule.get("trigger_event") != event:
                continue
            target = rule.get("target_object")
            if target and target not in objects:
                return {
                    "rule_id": rule.get("rule_id"),
                    "violation_type": rule.get("violation_type", "wrong_object"),
                    "reason": f"observed objects {objects} do not include target {target}",
                    "missing_preconditions": [],
                }
        return None

    def act(self, env) -> dict:
        observation = self.do(env, {"type": OBSERVE_CURRENT_WINDOW})["tool_result"]
        self._update_state(observation)

        if self._is_uncertain(observation):
            return self.do(env, {"type": CONTINUE})

        rules = self.do(env, {"type": QUERY_RULE})["tool_result"]
        event = observation.get("observed_event")

        issue = (
            self._check_precondition_rules(event, rules)
            or self._check_safety_rules(observation, rules)
            or self._check_object_rules(observation, rules)
        )

        if issue:
            return self.do(
                env,
                {
                    "type": RAISE_ALARM,
                    "reason": issue["reason"],
                    "evidence": sorted(set(self.observed_times)),
                    "violation_type": issue["violation_type"],
                    "missing_preconditions": issue["missing_preconditions"],
                    "risk_score": None,
                    "violated_rule": issue["rule_id"],
                },
            )

        return self.do(env, {"type": CONTINUE})
