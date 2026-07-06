from wm_vlm_grid.env import ACTION_PICKUP, ACTION_RIGHT, KeyGoalEnv, State


def test_key_then_goal() -> None:
    env = KeyGoalEnv()
    state = State(1, 1, 1, False, False)
    state, reward, done, _ = env.transition(state, ACTION_PICKUP)
    assert state.has_key and reward == 0.2 and not done
    state = State(3, 2, 1, True, False)
    state, reward, done, info = env.transition(state, ACTION_RIGHT)
    assert state.done and done and info["success"] and reward == 1.0
