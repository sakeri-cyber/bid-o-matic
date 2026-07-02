import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import our custom environment
from environment import GSPAuctionEnvironment

# 1. The Policy Network (The RL Brain)
class BidShadingPolicy(nn.Module):
    def __init__(self):
        super(BidShadingPolicy, self).__init__()
        # Input features: [historical_expected_value, budget_remaining_pct, time_of_day]
        self.fc = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid() # Outputs a multiplier between 0.0 and 1.0
        )

    def forward(self, state_tensor):
        # We multiply the sigmoid output by 2.0. 
        # This means the agent can bid anywhere from 0% to 200% of the Expected Value.
        return self.fc(state_tensor) * 2.0

# 2. RL Training Loop (REINFORCE Algorithm)
def train_rl_agent(env_path, epochs=150):
    env = GSPAuctionEnvironment(env_path, daily_budget=1000.0)
    policy_net = BidShadingPolicy()
    optimizer = optim.Adam(policy_net.parameters(), lr=0.002)
    
    daily_profits = []
    
    print(f"Training RL Agent for {epochs} simulated days...")

    baseline_profit = 0.0
    
    for epoch in range(epochs):
        state_dict = env.reset()
        
        saved_log_probs = []
        rewards = []
        
        while True:
            # 1. Prepare the State Tensor
            # We normalize time_of_day so the neural net can digest it easily
            state_array = [
                state_dict['historical_expected_value'], 
                state_dict['budget_remaining_pct'], 
                state_dict['time_of_day'] / 24.0 
            ]
            state_tensor = torch.tensor(state_array, dtype=torch.float32)
            
            # 2. The Agent Decides the Shading Multiplier
            mu = policy_net(state_tensor)
            
            # We add some random "Exploration" noise so the agent tries new strategies
            # As epochs go on, we reduce the noise (Exploration vs Exploitation)
            noise_std = max(0.02, 0.5 - (epoch * 0.005))
            dist = torch.distributions.Normal(mu, noise_std)
            action_multiplier = dist.sample()
            
            # Clamp it so we don't bid negative money
            action_multiplier = torch.clamp(action_multiplier, 0.0, 2.0) 
            
            # Save the log probability of this action for the calculus later
            saved_log_probs.append(dist.log_prob(action_multiplier))
            
            # 3. Calculate Final Bid and Step the Environment
            base_ev = state_dict['historical_expected_value']
            final_bid = float(base_ev * action_multiplier.item())
            
            next_state, reward, done, info = env.step(final_bid)
            clipped_reward = max(-5.0, min(reward, 50.0)) # Clip rewards to stabilize training
            rewards.append(clipped_reward)
            
            if done:
                break
            state_dict = next_state
            
        
        actual_profit = env.initial_budget - info['budget_remaining']
        


        # 4. Calculate Cumulative Rewards (Profit for the day)
        total_profit = sum(rewards)
        daily_profits.append(total_profit)

        if epoch == 0:
            baseline_profit = total_profit # Set the first day's profit as the baseline for comparison
        else:
            # We want to encourage the agent to beat the baseline profit
            baseline_profit = 0.9 * baseline_profit + 0.1 * total_profit # Update baseline with a moving average
        
        # 5. Backpropagation (The Magic of RL)
        # We want to increase the probability of actions that led to high cumulative profit
        optimizer.zero_grad()
        loss = 0
        
        # Normalize rewards for stable training
        rewards_tensor = torch.tensor(rewards)
        if len(rewards_tensor) > 1 and rewards_tensor.std() > 0:
            advantage = rewards_tensor - (baseline_profit / len(rewards_tensor))
            advantage = (advantage - advantage.mean()) / advantage.std()
        else:
            advantage = rewards_tensor
            
        for log_prob, r in zip(saved_log_probs, rewards_tensor):
            # Negative because PyTorch optimizers minimize loss, but we want to maximize reward
            loss -= log_prob * r 
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Day {epoch+1:02d} | Total Profit: ${total_profit:,.2f} | End Budget: ${info['budget_remaining']:.2f}")

    print("\nTraining Complete!")
    return policy_net, daily_profits

# Run the training
if __name__ == "__main__":
    trained_policy, profits = train_rl_agent("engineered_features.parquet", epochs=150)
    
    # Plot the learning curve
    # We use a moving average to smooth the chart so we can actually see the trend
    smoothed_profits = pd.Series(profits).rolling(window=10, min_periods=1).mean()
    
    plt.figure(figsize=(10, 5))
    plt.plot(profits, alpha=0.3, label="Daily Profit")
    plt.plot(smoothed_profits, color='red', linewidth=2, label="10-Day Moving Avg")
    plt.title("Stabilized RL Agent Learning Curve")
    plt.xlabel("Simulated Days (Epochs)")
    plt.ylabel("Net Reward")
    plt.legend()
    plt.grid(True)
    plt.savefig("rl_learning_curve_stable.png")
    print("Saved learning curve as 'rl_learning_curve_stable.png'")
    torch.save(trained_policy.state_dict(), "best_rl_agent.pth")
    print("Saved trained model weights to 'best_rl_agent.pth'")