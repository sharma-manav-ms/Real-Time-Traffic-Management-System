import gymnasium as gym
import numpy as np
import traci


class SumoTrafficEnv(gym.Env):

    def __init__(self, sumo_cfg):
        super(SumoTrafficEnv, self).__init__()

        self.sumo_cfg = sumo_cfg
        self.max_steps = 1000
        self.current_step = 0

        # Incoming lanes only (IMPORTANT)
        self.incoming_lanes = [
            "north_in_0",
            "south_in_0",
            "east_in_0",
            "west_in_0"
        ]

        # 2 signal phases
        self.action_space = gym.spaces.Discrete(2)

        # 4 lanes × (queue + speed) = 8 features
        self.observation_space = gym.spaces.Box(
            low=0,
            high=100,
            shape=(8,),
            dtype=np.float32
        )

    def start_sumo(self):
        traci.start(["sumo", "-c", self.sumo_cfg])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if traci.isLoaded():
            traci.close()

        self.start_sumo()
        self.current_step = 0

        state = self._get_state()
        return state, {}

    def step(self, action):

        traci.trafficlight.setPhase("center", int(action))
        traci.simulationStep()

        self.current_step += 1

        state = self._get_state()
        reward = self._compute_reward()

        terminated = self.current_step >= self.max_steps
        truncated = False

        return state, reward, terminated, truncated, {}

    def _get_state(self):

        state = []

        for lane in self.incoming_lanes:
            queue = traci.lane.getLastStepHaltingNumber(lane)
            speed = traci.lane.getLastStepMeanSpeed(lane)

            state.append(queue)
            state.append(speed)

        return np.array(state, dtype=np.float32)

    def _compute_reward(self):

        total_queue = 0
        total_wait = 0
        total_speed = 0

        for lane in self.incoming_lanes:
            total_queue += traci.lane.getLastStepHaltingNumber(lane)
            total_wait += traci.lane.getWaitingTime(lane)
            total_speed += traci.lane.getLastStepMeanSpeed(lane)

        avg_speed = total_speed / len(self.incoming_lanes)

        # Multi-objective reward
        reward = - (0.6 * total_queue +
                    0.3 * total_wait -
                    0.1 * avg_speed)

        return float(reward)

    def close(self):
        if traci.isLoaded():
            traci.close()