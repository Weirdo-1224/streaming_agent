from src.agents.base_agent import BaseAgent
from src.env.action import (
    CONTINUE,
    GET_RECENT_HISTORY,
    OBSERVE_CURRENT_WINDOW,
    QUERY_PROCEDURE,
    QUERY_RULE,
    RAISE_ALARM,
)
from src.memory.state_memory import StateMemory
from src.tools.rule_tool import RuleTool

ALARM_THRESHOLD = 0.7


class StateSeekAgent(BaseAgent):
    def __init__(self):
        super().__init__("StateSeekAgent")
        self.memory = StateMemory()

    def reset(self):
        self.tool_cost = 0
        self.actions = []
        self.alarm = None
        self.memory = StateMemory()

    def act(self, env) -> dict:
        observation = self.do(env, {"type": OBSERVE_CURRENT_WINDOW})["tool_result"]
        prior_steps = list(self.memory.completed_steps)
        self.memory.add_observation(observation)

        self.do(env, {"type": QUERY_PROCEDURE})
        rules = self.do(env, {"type": QUERY_RULE})["tool_result"]
        rule_tool = RuleTool(rules)

        risk_score = 0.0
        violation_type = None
        reason_parts = []
        violated_rule = None
        missing_preconditions = []

        for rule in rule_tool.get_rules_by_trigger_event(observation["observed_event"]):
            missing = rule_tool.check_preconditions(rule, prior_steps)
            if missing:
                missing_preconditions.extend(missing)
                violated_rule = rule.get("rule_id")
                risk_score += 0.7
                violation_type = rule.get("violation_type") or env.task_type
                reason_parts.append(f"{observation['observed_event']} missing {', '.join(missing)}")

        safety_rule = self._check_safety(observation, rules)
        if safety_rule:
            risk_score += 0.8
            violated_rule = safety_rule["rule_id"]
            violation_type = safety_rule.get("violation_type", "safety_rule_violation")
            reason_parts.append(safety_rule["reason"])

        object_issue = self._check_wrong_object(observation, rules)
        if object_issue:
            risk_score += 0.8
            violated_rule = object_issue["rule_id"]
            violation_type = object_issue.get("violation_type", "wrong_object")
            reason_parts.append(object_issue["reason"])

        if observation.get("confidence", 1.0) < 0.6:
            risk_score -= 0.2

        self.memory.risk_score = max(0.0, risk_score)
        if missing_preconditions:
            self.memory.missing_preconditions = missing_preconditions
        if reason_parts:
            self.memory.violations.append(
                {
                    "t": observation["t"],
                    "violation_type": violation_type,
                    "reason": "; ".join(reason_parts),
                    "violated_rule": violated_rule,
                }
            )

        if self.memory.risk_score >= ALARM_THRESHOLD:
            evidence = self.memory.evidence_times()
            if len(evidence) < 2 and observation["t"] > 0:
                self.do(env, {"type": GET_RECENT_HISTORY, "k": 3})
            return self.do(
                env,
                {
                    "type": RAISE_ALARM,
                    "reason": "; ".join(reason_parts),
                    "evidence": evidence,
                    "violation_type": violation_type or env.task_type,
                    "missing_preconditions": sorted(set(missing_preconditions)),
                    "risk_score": round(self.memory.risk_score, 3),
                    "violated_rule": violated_rule,
                },
            )

        return self.do(env, {"type": CONTINUE})

    def result(self, episode_id: str) -> dict:
        return super().result(episode_id, self.memory.snapshot())

    @staticmethod
    def _check_safety(observation: dict, rules: list[dict]) -> dict | None:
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
                        "rule_id": rule["rule_id"],
                        "violation_type": rule.get("violation_type", "safety_rule_violation"),
                        "reason": f"{person_id} entered {region} without {', '.join(missing)}",
                    }
        return None

    @staticmethod
    def _check_wrong_object(observation: dict, rules: list[dict]) -> dict | None:
        for rule in rules:
            if rule.get("type") != "object_match":
                continue
            if rule.get("trigger_event") != observation.get("observed_event"):
                continue
            target = rule.get("target_object")
            if target and target not in observation.get("objects", []):
                return {
                    "rule_id": rule["rule_id"],
                    "violation_type": rule.get("violation_type", "wrong_object"),
                    "reason": f"observed objects {observation.get('objects', [])} do not include target {target}",
                }
        return None
