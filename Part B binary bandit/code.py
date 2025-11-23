import numpy as np
import matplotlib.pyplot as plt

class EpsilonGreedyAgent:
    def __init__(self, epsilon, n_actions):
        self.epsilon = epsilon
        self.n_actions = n_actions
        self.q_values = np.zeros(n_actions)
        self.action_counts = np.zeros(n_actions)

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            # Break ties randomly
            max_q = np.max(self.q_values)
            actions_with_max_q = [i for i in range(self.n_actions) if self.q_values[i] == max_q]
            return np.random.choice(actions_with_max_q)

    def update(self, action, reward):
        self.action_counts[action] += 1
        # Sample Average Method (1/N)
        step_size = 1.0 / self.action_counts[action]
        self.q_values[action] += step_size * (reward - self.q_values[action])

# Environments
def bandit_A(action):
    # Probabilities of success for action 0 and 1
    probs = [0.1, 0.2] 
    return 1 if np.random.rand() < probs[action] else 0

def bandit_B(action):
    # Probabilities of success for action 0 and 1
    probs = [0.8, 0.9]
    return 1 if np.random.rand() < probs[action] else 0

def run_experiment(bandit_env, episodes=1000):
    agent = EpsilonGreedyAgent(epsilon=0.1, n_actions=2)
    rewards = []
    for _ in range(episodes):
        action = agent.select_action()
        reward = bandit_env(action)
        agent.update(action, reward)
        rewards.append(reward)
    return rewards, agent.q_values

# Run
r_A, q_A = run_experiment(bandit_A)
r_B, q_B = run_experiment(bandit_B)

print(f"Bandit A Final Q-Values: {q_A} (Expected: [0.1, 0.2])")
print(f"Bandit B Final Q-Values: {q_B} (Expected: [0.8, 0.9])")

# Plot
plt.figure(figsize=(12, 5))
plt.plot(np.cumsum(r_A) / np.arange(1, len(r_A)+1), label='Bandit A (Optimal 0.2)')
plt.plot(np.cumsum(r_B) / np.arange(1, len(r_B)+1), label='Bandit B (Optimal 0.9)')
plt.legend()
plt.title("Average Reward over Time (Binary Bandit)")
plt.xlabel("Episodes")
plt.ylabel("Average Reward")
plt.grid(True)
plt.show()