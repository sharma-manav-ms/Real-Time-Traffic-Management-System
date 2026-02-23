import numpy as np
import traci

def evaluate_model(model, env, episodes=5):

    rewards = []
    avg_queues = []
    avg_waits = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False

        total_reward = 0
        total_queue = 0
        total_wait = 0
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated
            total_reward += reward

            for lane in env.incoming_lanes:
                total_queue += traci.lane.getLastStepHaltingNumber(lane)
                total_wait += traci.lane.getWaitingTime(lane)

            steps += 1

        rewards.append(total_reward)
        avg_queues.append(total_queue / steps)
        avg_waits.append(total_wait / steps)

    print("Evaluation Results:")
    print("Avg Reward:", np.mean(rewards))
    print("Avg Queue Length:", np.mean(avg_queues))
    print("Avg Waiting Time:", np.mean(avg_waits))