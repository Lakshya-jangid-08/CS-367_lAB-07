import numpy as np
import matplotlib.pyplot as plt

class NonStationaryBandit:
    def __init__(self, arms=10):
        self.arms = arms
        self.mean_rewards = np.zeros(arms) # Start equal at 0
        
    def step(self, action):
        reward = np.random.normal(self.mean_rewards[action], 1)
        
        # Task 3: Random Walk
        # "adding a normally distributed increment... to all mean-rewards"
        self.mean_rewards += np.random.normal(0, 0.01, self.arms)
        
        return reward

class Agent:
    def __init__(self, arms, epsilon=0.1, constant_step=None):
        self.arms = arms
        self.epsilon = epsilon
        self.constant_step = constant_step # If None, use sample average (1/n)
        self.q_values = np.zeros(arms)
        self.action_counts = np.zeros(arms)
        
    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.arms)
        return np.argmax(self.q_values)
    
    def update(self, action, reward):
        self.action_counts[action] += 1
        
        # Task 4 Logic: Choose between 1/n or constant alpha
        if self.constant_step:
            alpha = self.constant_step
        else:
            alpha = 1.0 / self.action_counts[action]
            
        self.q_values[action] += alpha * (reward - self.q_values[action])

# Experiment
steps = 10000
bandit_std = NonStationaryBandit()
bandit_mod = NonStationaryBandit() # Separate instance to avoid interference, or reuse carefully

agent_standard = Agent(10, constant_step=None) # Sample Average
agent_modified = Agent(10, constant_step=0.1)  # Modified Epsilon Greedy

rewards_std = []
rewards_mod = []

for _ in range(steps):
    # Run Standard
    a = agent_standard.select_action()
    r = bandit_std.step(a)
    agent_standard.update(a, r)
    rewards_std.append(r)
    
    # Run Modified
    a = agent_modified.select_action()
    r = bandit_mod.step(a)
    agent_modified.update(a, r)
    rewards_mod.append(r)

# Plotting with Moving Average for clarity
def moving_avg(data, window=100):
    return np.convolve(data, np.ones(window), 'valid') / window

plt.figure(figsize=(12, 6))
plt.plot(moving_avg(rewards_std), label='Standard Agent (Sample Average)', alpha=0.6)
plt.plot(moving_avg(rewards_mod), label='Modified Agent (Constant Alpha=0.1)', alpha=0.8)
plt.title("Non-Stationary Bandit: Standard vs Modified Agent")
plt.xlabel("Steps")
plt.ylabel("Reward (Moving Avg)")
plt.legend()
plt.grid()
plt.savefig('non_stationary.png')
plt.show()