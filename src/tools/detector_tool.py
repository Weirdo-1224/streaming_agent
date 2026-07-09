class DetectorTool:
    @staticmethod
    def recognize_action(observation: dict) -> str:
        return observation.get("observed_event", "")

    @staticmethod
    def detect_person_state(observation: dict) -> dict:
        return observation.get("person_state", {})

    @staticmethod
    def detect_device_state(observation: dict) -> dict:
        return observation.get("device_state", {})

    @staticmethod
    def detect_region_state(observation: dict) -> dict:
        return observation.get("region_state", {})

    @classmethod
    def run(cls, detector_name: str, observation: dict):
        detector = getattr(cls, detector_name, cls.recognize_action)
        return detector(observation)
