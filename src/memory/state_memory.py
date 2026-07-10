from copy import deepcopy


class StateMemory:
    def __init__(
        self,
        use_person_state: bool = True,
        use_device_state: bool = True,
        use_evidence_buffer: bool = True,
    ):
        self.completed_steps = []
        self.current_step = None
        self.person_state = {}
        self.device_state = {}
        self.region_state = {}
        self.evidence_buffer = []
        self.missing_preconditions = []
        self.violations = []
        self.risk_score = 0.0
        self.conflicts = []
        self.hidden_issues = []
        self._use_person_state = use_person_state
        self._use_device_state = use_device_state
        self._use_evidence_buffer = use_evidence_buffer

    def add_observation(self, observation: dict) -> None:
        event = observation.get("observed_event")
        self.current_step = event
        if event and event not in self.completed_steps:
            self.completed_steps.append(event)
        if self._use_person_state:
            self.person_state.update(observation.get("person_state", {}))
        if self._use_device_state:
            self.device_state.update(observation.get("device_state", {}))
        self.region_state.update(observation.get("region_state", {}))
        if self._use_evidence_buffer:
            self.evidence_buffer.append(
                {
                    "t": observation.get("t"),
                    "event": event,
                    "observation_text": observation.get("observation_text", ""),
                    "source": "observe_current_window",
                    "confidence": observation.get("confidence", 0.0),
                }
            )

    def evidence_times(self) -> list[int]:
        return [item["t"] for item in self.evidence_buffer if item.get("t") is not None]

    def snapshot(self) -> dict:
        return deepcopy(self.__dict__)
