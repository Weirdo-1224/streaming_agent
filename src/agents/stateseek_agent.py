from src.agents.base_agent import BaseAgent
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
)
from src.memory.state_memory import StateMemory
from src.tools.rule_tool import RuleTool

ALARM_THRESHOLD = 0.7
CONFIDENCE_THRESHOLD = 0.6
HIGH_CONFIDENCE = 0.85
MAX_TOOL_BUDGET = 20

# High-cost tools subject to the active-seeking budget and value test.
HIGH_COST_TOOLS = {DETECTOR, ZOOM_REGION, QUERY_SENSOR, QUERY_RULE_DETAIL}

# Events that are considered high-risk when listed as possible_events.
HIGH_RISK_EVENTS = {
    "operate_device",
    "operate_device_A",
    "operate_device_B",
    "enter_high_voltage_area",
    "submit_result",
}


class StateSeekAgent(BaseAgent):
    """Streaming agent with state memory and heuristic active evidence seeking.

    The first-version tool selection below is a heuristic approximation of an
    uncertainty/value-based policy: it triggers high-cost tools when estimated
    value (risk + uncertainty + evidence gap - 0.1 * cost) exceeds a threshold.
    """

    def __init__(
        self,
        name: str = "StateSeekAgent",
        use_person_state: bool = True,
        use_device_state: bool = True,
        use_evidence_buffer: bool = True,
        use_risk_score: bool = True,
        use_recheck: bool = True,
        use_rule_verification: bool = True,
        max_tool_budget: int = MAX_TOOL_BUDGET,
    ):
        super().__init__(name)
        self.use_person_state = use_person_state
        self.use_device_state = use_device_state
        self.use_evidence_buffer = use_evidence_buffer
        self.use_risk_score = use_risk_score
        self.use_recheck = use_recheck
        self.use_rule_verification = use_rule_verification
        self.max_tool_budget = max_tool_budget
        self.memory = StateMemory(
            use_person_state=use_person_state,
            use_device_state=use_device_state,
            use_evidence_buffer=use_evidence_buffer,
        )
        self._observed_times: list[int] = []
        self._high_cost_budget_used = 0
        self._alarm_raised = False

    def reset(self):
        self.tool_cost = 0
        self.actions = []
        self.alarm = None
        self.memory = StateMemory(
            use_person_state=self.use_person_state,
            use_device_state=self.use_device_state,
            use_evidence_buffer=self.use_evidence_buffer,
        )
        self._observed_times = []
        self._high_cost_budget_used = 0
        self._alarm_raised = False

    def _evidence(self) -> list[int]:
        if self.use_evidence_buffer:
            return self.memory.evidence_times()
        return sorted(set(self._observed_times))

    def _high_cost_remaining(self) -> int:
        return max(0, self.max_tool_budget - self._high_cost_budget_used)

    def _spend_high_cost(self, cost: int) -> None:
        self._high_cost_budget_used += cost

    def _is_high_cost(self, action_type: str) -> bool:
        return action_type in HIGH_COST_TOOLS

    def _record_tool_result(self, observation_t: int, action_type: str, result, confidence: float | None = None):
        """Store a tool result in the evidence buffer using the original observation timestamp."""
        if not self.use_evidence_buffer:
            return
        self.memory.evidence_buffer.append(
            {
                "t": observation_t,
                "event": f"tool:{action_type}",
                "observation_text": str(result),
                "source": action_type,
                "confidence": confidence if confidence is not None else 0.0,
            }
        )

    def _update_state_from_hidden(self, data: dict) -> None:
        """Integrate hidden evidence into StateMemory."""
        if not isinstance(data, dict):
            return
        if self.use_person_state:
            self.memory.person_state.update(data.get("person_state", {}))
        if self.use_device_state:
            self.memory.device_state.update(data.get("device_state", {}))
        self.memory.region_state.update(data.get("region_state", {}))
        self.memory.conflicts.extend(data.get("conflicts", []))

    def _integrate_detector(self, observation_t: int, result: dict) -> None:
        confidence = result.get("confidence", 0.0)
        self._record_tool_result(observation_t, DETECTOR, result, confidence)
        if result.get("available") is False:
            return
        # Detector may provide explicit state or a semantic result string.
        detector_result = result.get("result", result)
        if isinstance(detector_result, dict):
            self._update_state_from_hidden(detector_result)
        if result.get("finding") in {"device_B_operated", "device_B_operated_without_inspection"}:
            self._update_state_from_hidden({"device_state": {"device_B": {"status": "operated"}}})
        if result.get("missing_preconditions"):
            self.memory.missing_preconditions.extend(result["missing_preconditions"])
            self.memory.risk_score = max(self.memory.risk_score, 0.8)
            self.memory.hidden_issues.append(
                {
                    "rule_id": None,
                    "violation_type": "procedure_order_error",
                    "reason": result["reason"],
                    "missing_preconditions": result.get("missing_preconditions", []),
                }
            )
        if result.get("finding") in {"grounding_wire_missing", "device_B_operated", "device_B_operated_without_inspection"}:
            self.memory.risk_score = max(self.memory.risk_score, 0.8)
        if result.get("reason"):
            self.memory.conflicts.append(
                {"t": observation_t, "source": DETECTOR, "reason": result["reason"]}
            )

    def _integrate_zoom(self, observation_t: int, result: dict) -> None:
        confidence = result.get("confidence", 0.0)
        self._record_tool_result(observation_t, ZOOM_REGION, result, confidence)
        if result.get("available") is False:
            return
        zoom_result = result.get("result", result)
        if isinstance(zoom_result, dict):
            self._update_state_from_hidden(zoom_result)
        finding = result.get("finding", "")
        if finding in {"grounding_wire_missing", "device_B_operated", "device_B_operated_without_inspection", "device_B_label"}:
            self.memory.risk_score = max(self.memory.risk_score, 0.8)
            self.memory.hidden_issues.append(
                {
                    "rule_id": None,
                    "violation_type": "wrong_object",
                    "reason": result["reason"],
                    "missing_preconditions": [],
                }
            )
        if result.get("reason"):
            self.memory.conflicts.append(
                {"t": observation_t, "source": ZOOM_REGION, "reason": result["reason"]}
            )

    def _integrate_sensor(self, observation_t: int, result: dict) -> None:
        confidence = result.get("confidence", 0.0)
        self._record_tool_result(observation_t, QUERY_SENSOR, result, confidence)
        if result.get("available") is False:
            return
        sensor_result = result.get("result", result)
        if isinstance(sensor_result, dict):
            self._update_state_from_hidden(sensor_result)
        reading = sensor_result.get("reading", result.get("reading", {})) if isinstance(sensor_result, dict) else {}
        if isinstance(reading, dict):
            if reading.get("power_status") == "on" or reading.get("voltage") == "live":
                self.memory.risk_score = max(self.memory.risk_score, 0.8)
                self.memory.hidden_issues.append(
                    {
                        "rule_id": None,
                        "violation_type": "procedure_order_error",
                        "reason": f"sensor reading {reading} conflicts with visual report",
                        "missing_preconditions": [],
                    }
                )
                self.memory.conflicts.append(
                    {
                        "t": observation_t,
                        "source": QUERY_SENSOR,
                        "reason": f"sensor reading {reading} conflicts with visual report",
                    }
                )
            if reading.get("gloves") == "off":
                self.memory.risk_score = max(self.memory.risk_score, 0.8)
                self.memory.hidden_issues.append(
                    {
                        "rule_id": None,
                        "violation_type": "safety_rule_violation",
                        "reason": "glove sensor reports gloves off",
                        "missing_preconditions": [],
                    }
                )
                self.memory.conflicts.append(
                    {
                        "t": observation_t,
                        "source": QUERY_SENSOR,
                        "reason": "glove sensor reports gloves off",
                    }
                )

    def _integrate_rule_detail(self, observation_t: int, result, rule_id: str) -> None:
        confidence = 1.0 if result else 0.0
        self._record_tool_result(observation_t, QUERY_RULE_DETAIL, result, confidence)

    def _maybe_recheck(self, env, observation: dict) -> None:
        """Low-cost history recheck when evidence is still thin."""
        if not self.use_recheck:
            return
        evidence = self._evidence()
        if len(evidence) < 2 and observation["t"] > 0:
            self.do(env, {"type": GET_RECENT_HISTORY, "k": 3})

    def _uncertainty_score(self, observation: dict) -> float:
        score = 0.0
        if observation.get("ambiguous", False):
            score += 0.3
        if observation.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
            score += 0.3
        if observation.get("observed_event") == "unknown":
            score += 0.3
        possible = observation.get("possible_events", [])
        if possible and any(event in HIGH_RISK_EVENTS for event in possible):
            score += 0.2
        if self._has_device_state_conflict(observation):
            score += 0.3
        return min(1.0, score)

    @staticmethod
    def _has_device_state_conflict(observation: dict) -> bool:
        """Detect visible device-state contradictions that warrant a sensor query."""
        device_state = observation.get("device_state", {})
        for device_id, state in device_state.items():
            if not isinstance(state, dict):
                continue
            status = state.get("status")
            if status == "power_off" and (state.get("indicator") == "on" or state.get("voltage") == "live"):
                return True
            if status == "operated" and state.get("voltage") == "live":
                return True
        person_state = observation.get("person_state", {})
        for person_id, state in person_state.items():
            if not isinstance(state, dict):
                continue
            if state.get("gloves") == "on" and state.get("glove_sensor") == "off":
                return True
        return False

    def _evidence_gap_score(self, observation: dict, issues: list[dict]) -> float:
        if issues:
            return min(1.0, 0.3 * len(issues))
        # Ambiguous frames with multiple candidate devices create an evidence gap
        # that zoom_region can close.
        if observation.get("ambiguous", False):
            devices = [obj for obj in observation.get("objects", []) if obj.startswith("device_")]
            if len(devices) > 1:
                return 0.4
        return 0.0

    def _tool_value(self, action_type: str, risk_score: float, uncertainty_score: float, evidence_gap_score: float, env) -> float:
        cost = env._tool_costs.get(action_type, 0)
        return risk_score + uncertainty_score + evidence_gap_score - 0.1 * cost

    def _has_strong_hidden_evidence(self) -> bool:
        """Return True if a tool already provided high-confidence sufficient evidence."""
        for entry in self.memory.evidence_buffer:
            if entry.get("source") in HIGH_COST_TOOLS and entry.get("confidence", 0.0) >= HIGH_CONFIDENCE:
                return True
        return False

    def _call_tool(self, env, action_type: str, observation: dict, **params) -> dict | None:
        if self._alarm_raised:
            return None
        cost = env._tool_costs.get(action_type, 0)
        if self._is_high_cost(action_type):
            if self._high_cost_remaining() < cost:
                return None
            self._spend_high_cost(cost)
        action = {"type": action_type, **params}
        result = self.do(env, action)["tool_result"]
        return result if isinstance(result, dict) else {"result": result, "available": True}

    def _active_seek(self, env, observation: dict, rules: list[dict], issues: list[dict]) -> dict | None:
        """Heuristic active tool selection; returns the tool result or None."""
        if not self.use_recheck or self._alarm_raised:
            return None

        risk_score = self.memory.risk_score
        uncertainty = self._uncertainty_score(observation)
        gap = self._evidence_gap_score(observation, issues)

        # Build candidate tools with their triggering conditions and parameters.
        candidates = []
        event = observation.get("observed_event", "")
        objects = observation.get("objects", [])
        device_state = observation.get("device_state", {})

        # Detector trigger conditions.
        if (
            observation.get("ambiguous", False)
            or observation.get("confidence", 1.0) < CONFIDENCE_THRESHOLD
            or event == "unknown"
            or any(e in HIGH_RISK_EVENTS for e in observation.get("possible_events", []))
            or issues
        ):
            candidates.append(
                (DETECTOR, {"detector_name": "recognize_action"}, "detect action/state")
            )

        # Zoom trigger conditions: multiple devices, object uncertainty, or ambiguous
        # operation where the target region/object needs closer inspection.
        devices = [obj for obj in objects if obj.startswith("device_")]
        if (
            len(devices) > 1
            or any(issue.get("violation_type") == "wrong_object" for issue in issues)
            or (observation.get("ambiguous", False) and devices)
        ):
            target = devices[0] if devices else observation.get("target_object", "device_A")
            candidates.append((ZOOM_REGION, {"target": target}, "resolve object identity"))

        # Sensor trigger conditions: device/person state conflict or unclear state change.
        if device_state or issues:
            device_id = next(iter(device_state), "device_A") if isinstance(device_state, dict) else "device_A"
            candidates.append((QUERY_SENSOR, {"device_id": device_id}, "resolve device state conflict"))

        # Rule detail trigger: when rule conflict is suspected.
        if issues and issues[0].get("violated_rule"):
            candidates.append(
                (QUERY_RULE_DETAIL, {"rule_id": issues[0]["violated_rule"]}, "clarify rule details")
            )

        if not candidates:
            return None

        # Avoid redundant tool calls once strong evidence already exists.
        if self._has_strong_hidden_evidence():
            return None

        # Pick the highest-value candidate that passes the value threshold.
        best = None
        best_value = -1.0
        for action_type, params, _reason in candidates:
            value = self._tool_value(action_type, risk_score, uncertainty, gap, env)
            if value >= 0.5 and value > best_value:
                best = (action_type, params)
                best_value = value

        if best is None:
            return None

        action_type, params = best
        result = self._call_tool(env, action_type, observation, **params)
        if result is None:
            return None

        observation_t = observation["t"]
        if action_type == DETECTOR:
            self._integrate_detector(observation_t, result)
        elif action_type == ZOOM_REGION:
            self._integrate_zoom(observation_t, result)
        elif action_type == QUERY_SENSOR:
            self._integrate_sensor(observation_t, result)
        elif action_type == QUERY_RULE_DETAIL:
            self._integrate_rule_detail(observation_t, result, params.get("rule_id", ""))

        # Fallback: if the chosen tool is unavailable or low confidence, try the next best candidate.
        if result.get("available") is False or result.get("confidence", 0.0) < HIGH_CONFIDENCE:
            for action_type2, params2, _reason in candidates:
                if (action_type2, params2) == best:
                    continue
                value2 = self._tool_value(action_type2, risk_score, uncertainty, gap, env)
                if value2 >= 0.5:
                    result2 = self._call_tool(env, action_type2, observation, **params2)
                    if result2 is None:
                        continue
                    if action_type2 == DETECTOR:
                        self._integrate_detector(observation_t, result2)
                    elif action_type2 == ZOOM_REGION:
                        self._integrate_zoom(observation_t, result2)
                    elif action_type2 == QUERY_SENSOR:
                        self._integrate_sensor(observation_t, result2)
                    elif action_type2 == QUERY_RULE_DETAIL:
                        self._integrate_rule_detail(observation_t, result2, params2.get("rule_id", ""))
                    if result2.get("available") is not False and result2.get("confidence", 0.0) >= HIGH_CONFIDENCE:
                        break

        return result

    def _evaluate(self, observation: dict, rules: list[dict]) -> tuple[float, list[dict], str | None, str | None, list[str]]:
        """Return (risk_score, issues, violation_type, violated_rule, missing_preconditions)."""
        prior_steps = list(self.memory.completed_steps)
        risk_score = 0.0
        violation_type = None
        issues = []
        violated_rule = None
        missing_preconditions = []

        if not self.use_rule_verification:
            return risk_score, issues, violation_type, violated_rule, missing_preconditions

        rule_tool = RuleTool(rules)
        event = observation.get("observed_event")

        for rule in rule_tool.get_rules_by_trigger_event(event):
            missing = rule_tool.check_preconditions(rule, prior_steps)
            if missing:
                missing_preconditions.extend(missing)
                violated_rule = rule.get("rule_id")
                risk_score += 0.7
                violation_type = rule.get("violation_type") or "procedure_order_error"
                issues.append(
                    {
                        "rule_id": violated_rule,
                        "violation_type": violation_type,
                        "reason": f"{event} missing {', '.join(missing)}",
                        "missing_preconditions": missing,
                    }
                )

        if self.use_person_state:
            safety_issue = self._check_safety(observation, rules)
            if safety_issue:
                risk_score += 0.8
                violated_rule = safety_issue["rule_id"]
                violation_type = safety_issue.get("violation_type", "safety_rule_violation")
                issues.append(
                    {
                        "rule_id": violated_rule,
                        "violation_type": violation_type,
                        "reason": safety_issue["reason"],
                        "missing_preconditions": [],
                    }
                )

        if self.use_device_state:
            object_issue = self._check_wrong_object(observation, rules)
            if object_issue:
                risk_score += 0.8
                violated_rule = object_issue["rule_id"]
                violation_type = object_issue.get("violation_type", "wrong_object")
                issues.append(
                    {
                        "rule_id": violated_rule,
                        "violation_type": violation_type,
                        "reason": object_issue["reason"],
                        "missing_preconditions": [],
                    }
                )

        # Visible state contradictions (e.g. power_off but indicator on) raise
        # risk enough to justify a sensor query.
        if self._has_device_state_conflict(observation):
            risk_score += 0.5
            violation_type = violation_type or "conflicting_state"
            issues.append(
                {
                    "rule_id": violated_rule,
                    "violation_type": violation_type,
                    "reason": "visible state contains a device/person state conflict",
                    "missing_preconditions": [],
                }
            )

        return risk_score, issues, violation_type, violated_rule, missing_preconditions

    def _build_alarm_reason(self, issues: list[dict]) -> str:
        return "; ".join(issue["reason"] for issue in issues)

    def _raise_alarm(self, env, issues: list[dict], violation_type: str | None, violated_rule: str | None, missing_preconditions: list[str]):
        if self._alarm_raised:
            return self.do(env, {"type": CONTINUE})
        self._alarm_raised = True
        reason = self._build_alarm_reason(issues)
        return self.do(
            env,
            {
                "type": RAISE_ALARM,
                "reason": reason,
                "evidence": self._evidence(),
                "violation_type": violation_type or env.task_type,
                "missing_preconditions": sorted(set(missing_preconditions)),
                "risk_score": round(self.memory.risk_score, 3) if self.use_risk_score else None,
                "violated_rule": violated_rule,
            },
        )

    def _insufficient_evidence(self, observation: dict, tool_result) -> bool:
        """Return True if the current evidence is not strong enough to alarm."""
        if observation.get("ambiguous", False) or observation.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
            if not self._has_strong_hidden_evidence():
                return True
        return False

    def act(self, env) -> dict:
        observation = self.do(env, {"type": OBSERVE_CURRENT_WINDOW})["tool_result"]
        self.memory.add_observation(observation)
        if not self.use_evidence_buffer:
            self._observed_times.append(observation["t"])

        if self._alarm_raised:
            return self.do(env, {"type": CONTINUE})

        rules = []
        if self.use_rule_verification:
            self.do(env, {"type": QUERY_PROCEDURE})
            rules = self.do(env, {"type": QUERY_RULE})["tool_result"]

        risk_score, issues, violation_type, violated_rule, missing_preconditions = self._evaluate(
            observation, rules
        )

        if self.use_risk_score:
            if observation.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
                risk_score -= 0.2
            self.memory.risk_score = max(0.0, risk_score)
        else:
            self.memory.risk_score = 0.0

        if missing_preconditions:
            self.memory.missing_preconditions = missing_preconditions
        if issues:
            self.memory.violations.extend(
                {
                    "t": observation["t"],
                    "violation_type": issue["violation_type"],
                    "reason": issue["reason"],
                    "violated_rule": issue["rule_id"],
                }
                for issue in issues
            )

        # Active evidence seeking when uncertainty or risk justifies it.
        tool_result = None
        if self.use_recheck and issues or self._uncertainty_score(observation) > 0.0:
            tool_result = self._active_seek(env, observation, rules, issues)

        # Re-evaluate after integrating hidden evidence.
        if tool_result is not None and self.memory.conflicts:
            risk_score, new_issues, violation_type, violated_rule, missing_preconditions = self._evaluate(
                observation, rules
            )
            # Merge hidden issues discovered by active tools.
            seen_reasons = {issue["reason"] for issue in new_issues}
            for issue in self.memory.hidden_issues:
                if issue["reason"] not in seen_reasons:
                    new_issues.append(issue)
                    seen_reasons.add(issue["reason"])
            issues = new_issues
            # Integrate any new missing preconditions from hidden evidence.
            if missing_preconditions:
                self.memory.missing_preconditions = missing_preconditions
            if self.use_risk_score:
                self.memory.risk_score = max(self.memory.risk_score, max(0.0, risk_score))

        if not issues:
            return self.do(env, {"type": CONTINUE})

        # Never alarm on insufficient evidence.
        if self._insufficient_evidence(observation, tool_result):
            self._maybe_recheck(env, observation)
            return self.do(env, {"type": CONTINUE})

        if not self.use_risk_score or self.memory.risk_score >= ALARM_THRESHOLD:
            self._maybe_recheck(env, observation)
            return self._raise_alarm(
                env, issues, violation_type, violated_rule, missing_preconditions
            )

        return self.do(env, {"type": CONTINUE})

    def result(self, episode_id: str) -> dict:
        return super().result(episode_id, self.memory.snapshot())

    def _check_safety(self, observation: dict, rules: list[dict]) -> dict | None:
        for rule in rules:
            if rule.get("type") != "safety":
                continue
            region = rule.get("target_region")
            required_ppe = rule.get("required_ppe", [])
            for person_id, state in self.memory.person_state.items():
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

    def _check_wrong_object(self, observation: dict, rules: list[dict]) -> dict | None:
        for rule in rules:
            if rule.get("type") != "object_match":
                continue
            if rule.get("trigger_event") != observation.get("observed_event"):
                continue
            target = rule.get("target_object")
            operated_devices = [
                device_id
                for device_id, state in self.memory.device_state.items()
                if isinstance(state, dict) and state.get("status") == "operated"
            ]
            if target and operated_devices and any(device_id != target for device_id in operated_devices):
                actual = next(device_id for device_id in operated_devices if device_id != target)
                return {
                    "rule_id": rule["rule_id"],
                    "violation_type": rule.get("violation_type", "wrong_object"),
                    "reason": f"rule targets {target}, but tool-confirmed state shows {actual} operated",
                }
            if target and target not in observation.get("objects", []):
                return {
                    "rule_id": rule["rule_id"],
                    "violation_type": rule.get("violation_type", "wrong_object"),
                    "reason": f"observed objects {observation.get('objects', [])} do not include target {target}",
                }
        return None