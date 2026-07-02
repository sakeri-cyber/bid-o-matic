import torch
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from environment import GSPAuctionEnvironment
from rl_agent import BidShadingPolicy # Import your PyTorch class
from xgboost_agent import XGBoostBiddingAgent

def run_tournament(env_path, rl_model_path=None):
    # We set a fixed seed so all agents see the EXACT same traffic today
    import random
    import numpy as np
    random.seed(42)
    np.random.seed(42)
    
    print("Initializing Tournament Environment...")
    env = GSPAuctionEnvironment(env_path, daily_budget=1000.0)
    
    # Load the trained RL model
    rl_policy = BidShadingPolicy()
    rl_policy.load_state_dict(torch.load('best_rl_agent.pth'))
    rl_policy.eval() # Turn off training mode
    
    # Load the trained XGBoost model
    xgb_classifier = xgb.XGBClassifier()
    xgb_classifier.load_model("xgboost_cvr_model.json")
    xgb_agent = XGBoostBiddingAgent(xgb_classifier)
    
    agents = {
        "Baseline (Flat $2.00)": [],
        "XGBoost (Greedy EV)": [],
        "RL Agent (Shaded EV)": []
    }
    
    for agent_name in agents.keys():
        print(f"\nRunning {agent_name}...")
        state_dict = env.reset()
        cumulative_profit = 0
        profit_history = []
        
        while True:
            ev = state_dict['historical_expected_value']
            
            # Agent Logic
            if agent_name == "Baseline (Flat $2.00)":
                bid = 2.00
            
            elif agent_name == "XGBoost (Greedy EV)":
                bid = xgb_agent.predict_bid(state_dict)
                
            elif agent_name == "RL Agent (Shaded EV)":
                with torch.no_grad():
                    state_tensor = torch.tensor([
                        ev, 
                        state_dict['budget_remaining_pct'], 
                        state_dict['time_of_day'] / 24.0
                    ], dtype=torch.float32)
                    
                    multiplier = rl_policy(state_tensor).item()
                    bid = ev * multiplier
            
            # Execute the auction
            next_state, reward, done, info = env.step(bid)
            
            # We track the raw cumulative reward (Profit = Revenue - Ad Spend)
            cumulative_profit += reward
            profit_history.append(cumulative_profit)
            
            if done:
                end_step = env.current_step
                end_budget = info['budget_remaining']
                break
                
            state_dict = next_state
            
        agents[agent_name] = profit_history
        print(f"Result: Profit ${cumulative_profit:,.2f} | Survived {end_step} auctions | Budget Left: ${end_budget:.2f}")

    # Plot the Tournament Results
    plt.figure(figsize=(12, 6))
    for name, history in agents.items():
        plt.plot(history, label=name, linewidth=2)
        
    plt.title("Agent Bidding Strategies: Cumulative Profit Over 1 Day")
    plt.xlabel("Auctions Participated (Time)")
    plt.ylabel("Cumulative Profit ($)")
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("tournament_results.png")
    print("\nTournament complete. Saved chart as 'tournament_results.png'.")

if __name__ == "__main__":
    run_tournament("engineered_features.parquet")