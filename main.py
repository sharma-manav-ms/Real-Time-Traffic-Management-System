import os
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.sumo_env import SumoTrafficEnv
from rl.evaluate import evaluate_model


SUMO_CFG = r"C:\Users\sharm\Documents\MyCodes\Major_Project\traffic_drift_rl\sumo_clean\simple.sumocfg"


def make_env():
    env = SumoTrafficEnv(SUMO_CFG)
    env = Monitor(env)
    return env


if __name__ == "__main__":

    print("Creating environment...")
    env = DummyVecEnv([make_env])

    print("Initializing DQN model...")
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./tensorboard_logs/"
    )

    print("Initial Training Started...")
    model.learn(total_timesteps=300000)

    print("Training Complete.")

    print("Saving model...")
    model.save("dqn_traffic_model")

    print("Evaluating model...")
    evaluate_model(model, env.envs[0], episodes=5)

    print("Done.")