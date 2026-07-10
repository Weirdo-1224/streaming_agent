from src.agents.rule_only_agent import RuleOnlyStreamingAgent
from src.env.streaming_patrol_env import StreamingPatrolEnv
from src.utils.json_loader import load_episodes


ACTIVE_SEEKING_TOOLS = {"detector", "zoom_region", "query_sensor", "query_rule_detail"}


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


def test_rule_only_does_not_call_active_seeking_tools():
    episodes = load_episodes("data/episodes")
    for episode in episodes:
        agent = RuleOnlyStreamingAgent()
        result = run_agent(agent, episode)
        action_types = {action.get("type") for action in result["actions"]}
        assert ACTIVE_SEEKING_TOOLS.isdisjoint(action_types), (
            f"RuleOnlyStreamingAgent called active-seeking tools on {episode['episode_id']}: "
            f"{action_types & ACTIVE_SEEKING_TOOLS}"
        )


def test_rule_only_only_uses_visible_state():
    episodes = load_episodes("data/episodes")
    conflict_episodes = [ep for ep in episodes if ep["task_type"] == "conflicting_state_episode"]
    assert len(conflict_episodes) > 0

    for episode in conflict_episodes:
        agent = RuleOnlyStreamingAgent()
        result = run_agent(agent, episode)
        assert ACTIVE_SEEKING_TOOLS.isdisjoint(
            {action.get("type") for action in result["actions"]}
        )
