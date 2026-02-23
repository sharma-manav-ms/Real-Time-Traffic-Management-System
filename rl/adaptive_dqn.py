from stable_baselines3 import DQN

class AdaptiveDQN:

    def __init__(self, env):

        self.model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=64,
            gamma=0.99,
            target_update_interval=500,
            train_freq=4,
            gradient_steps=1,
            verbose=1
        )

    def train(self, timesteps=30000):
        self.model.learn(total_timesteps=timesteps)

    def predict(self, state):
        action, _ = self.model.predict(state, deterministic=False)
        return action

    def fine_tune(self, timesteps=2000):
        self.model.learn(total_timesteps=timesteps, reset_num_timesteps=False)