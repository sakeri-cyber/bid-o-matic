import pandas as pd
import numpy as np

class GSPAuctionEnvironment:
    def __init__(self, data_path, daily_budget=1000.0):
        print("Loading environment data...")

        self.dataset = pd.read_parquet(data_path)
        self.initial_budget = daily_budget

        self.episode_length = 10000
        self.reset()
    
    def reset(self):
        """Resets the environment for the next day"""

        self.current_step = 0
        self.current_budget = self.initial_budget

        self.daily_traffic = self.dataset.sample(n=self.episode_length).reset_index(drop=True)
        return self._get_state()
    
    def _get_state(self):
        """Returns the current user context to the Agent"""
        if self.current_step >= self.episode_length:
            return None
        
        row = self.daily_traffic.iloc[self.current_step]
        state = row.to_dict()
        state['budget_remaining_pct'] = self.current_budget / self.initial_budget
        return state

    
    def _simulate_competitors(self, expected_value):
        """
        Simulates 3 competitors bidding against us.
        They base their bigs on historically Expected Value (EV) 
        """

        # Competitor A: Aggressive (Bids 110% of EV on average)
        comp_a = max(0.01, np.random.normal(expected_value * 1.1, 0.2))
        
        # Competitor B: Conservative (Bids 80% of EV on average)
        comp_b = max(0.01, np.random.normal(expected_value * 0.8, 0.1))
        
        # Competitor C: Noisy/Random Startup (Bids anywhere from 50% to 150% of EV)
        comp_c = max(0.01, np.random.uniform(expected_value * 0.5, expected_value * 1.5))
        
        return [comp_a, comp_b, comp_c]
    
    def step(self, agent_bid):
        """
        Executes one auction. 
        Takes the Agent's bid, runs the GSP auction, and returns the reward.
        """
        if self.current_step >= self.episode_length or self.current_budget <= 0:
            return None, 0, True, {"msg": "Day over or Budget exhausted"}
        
        row = self.daily_traffic.iloc[self.current_step]
        expected_value = row['historical_expected_value']
        actual_conversion_value = row['conversion_value'] # 0 if they didn't convert
        incremental_prob = 1.0 - row['organic_probability']

        comp_bids = self._simulate_competitors(expected_value)

        all_bids = comp_bids + [agent_bid]
        all_bids.sort(reverse=True) # Sort highest to lowest
        
        won_auction = False
        cpc_paid = 0.0
        reward = 0.0

        if agent_bid >= all_bids[0]:
            won_auction = True
            cpc_paid = all_bids[1] + 0.01

            if self.current_budget >= cpc_paid:
                self.current_budget -= cpc_paid

                reward = (incremental_prob * actual_conversion_value) - cpc_paid
            
            else :
                won_auction = False
                cpc_paid = 0.0
            
        self.current_step += 1
        done = self.current_step >= self.episode_length or self.current_budget <= 0

        info = {
            'won': won_auction,
            'cpc_paid': cpc_paid,
            'competitor_max_bid': comp_bids[0] if comp_bids else 0,
            'budget_remaining': self.current_budget
        }


        next_state = self._get_state() if not done else None
        
        return next_state, reward, done, info

if __name__ == "__main__":
    env = GSPAuctionEnvironment("engineered_features.parquet")
    state = env.reset()
    print("Initial State:", state)
    
    # Let's blindly bid $2.00 and see what happens
    next_state, reward, done, info = env.step(agent_bid=2.00)
    print(f"Auction Result -> Reward: ${reward:.2f}, Info: {info}")

