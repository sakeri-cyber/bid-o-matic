# Technical Code Deep-Dive: Bid-O-Matic Bidding Simulator

This document provides a line-by-line, file-by-file technical explanation of the entire **Bid-O-Matic** codebase. It covers the logic, engineering design decisions, and mathematical implementation of each component.

---

## 🗺️ Index of Components
1. [🎲 data_generator.py](#1--data_generatorpy) - High-Fidelity Data Generation
2. [⚡ feature_engineering.py](#2--feature_engineeringpy) - Spark Context Aggregations
3. [🏛️ environment.py](#3--environmentpy) - Gym-style GSP Auction Environment
4. [🧠 xgboost_agent.py](#4--xgboost_agentpy) - Gradient Boosted CVR Predictor
5. [🕸️ dlrm_agent.py](#5--dlrm_agentpy) - PyTorch Sparse-Dense Embeddings
6. [🤖 rl_agent.py](#6--rl_agentpy) - Policy Network & REINFORCE Algorithm
7. [⚔️ evaluation_agents.py](#7--evaluation_agentspy) - Tournament Runner

---

## 1. 🎲 `data_generator.py`
This script generates a synthetic dataset containing **1,000,000 search sessions** modeling search traffic.

### Seed & Session Setup
```python
np.random.seed(42)
NUM_SESSIONS = 1_000_000
```
* **Why**: Fixing `random.seed` ensures that runs are completely reproducible. 1,000,000 sessions provide enough volume for high-accuracy machine learning predictions.

### Base User Context Generation
```python
devices = np.random.choice(['mobile', 'desktop', 'tablet'], size = NUM_SESSIONS, p=[0.6, 0.35, 0.05])
```
* **Why**: Models real-world mobile-heavy search behaviors ($60\%$ mobile, $35\%$ desktop, $5\%$ tablet).

```python
morning_searches = np.random.normal(loc=8, scale=1.5, size=int(NUM_SESSIONS * 0.3))
evening_searches = np.random.normal(loc=20, scale=2, size=int(NUM_SESSIONS * 0.7))
time_of_day = np.concatenate([morning_searches, evening_searches])
time_of_day = np.clip(time_of_day, 0, 23).astype(int)
np.random.shuffle(time_of_day)
```
* **Why**: Generates a **bimodal time distribution** (peaks around 8:00 AM and 8:00 PM) to model commute and leisure search trends, which is critical for learning budget-pacing behaviors.

### Destination City & Country Distributions
```python
keyword_indices = np.random.zipf(a=1.5, size=NUM_SESSIONS)
keyword_indices = np.clip(keyword_indices, 1, num_keywords)
keyword_id = np.array([f"kw_{idx:04d}" for idx in keyword_indices])
```
* **Why**: User keywords follow a **Zipfian Power-Law distribution** (a small number of keywords generate the vast majority of volume), replicating standard search engine query distributions.

### Hidden Conversion Probability Logic
To prevent simple linear models from easily solving the CVR prediction, we compute a non-linear latent score:
```python
hidden_score = (
    (query_intent_score * 2.5) + 
    (loyalty_tier * 0.5) - 
    (price_comp_index * 3.0) + 
    (np.where(devices == 'desktop', 0.5, 0.0)) - 
    (days_to_checkin * 0.01)
)
true_conversion_prob = 1 / (1 + np.exp(-hidden_score))
true_conversion_prob = np.clip(true_conversion_prob + np.random.normal(0, 0.05, NUM_SESSIONS), 0.001, 0.99)
```
* **Why**:
  * Represents the underlying ground truth mapping of contextual features to CVR.
  * Uses the **Logistic Sigmoid Function** $1 / (1 + e^{-x})$ to squash values into the range $[0, 1]$.
  * Adds Gaussian noise $\mathcal{N}(0, 0.05)$ to simulate unobserved variance (aleatoric uncertainty).

```python
did_convert = np.random.binomial(1, true_conversion_prob)
```
* **Why**: Models individual conversions as Bernoulli trials using the binomial distribution.

### Post-Click Behavioral Indicators
```python
scroll_depth = np.where(did_convert == 1, np.random.uniform(0.8, 1.0, NUM_SESSIONS), np.random.uniform(0.1, 0.9, NUM_SESSIONS))
bounce_rate = np.where(scroll_depth < 0.2, 1, 0)
```
* **Why**: Simulates behavioral variables. If the user converts, they scroll deep ($80\text{--}100\%$). If they bounce (scroll depth $< 20\%$), conversion probability is zero.

---

## 2. ⚡ `feature_engineering.py`
This script uses **Apache Spark** to run distributed historical feature aggregations on our raw dataset.

### Spark Setup
```python
spark = SparkSession.builder\
    .appName("FeatureEngineering")\
    .config("spark.driver.memory", "4g")\
    .getOrCreate()
```
* **Why**: Instantiates a PySpark Session. Allocating `4g` of driver memory prevents Java out-of-memory crashes during large table shuffles.

### Keyword Grouping Features
```python
keyword_stats = df.groupBy("keyword_id").agg(
    F.count("gclid").alias("kw_historical_volume"),
    F.mean("did_convert").alias("kw_historical_cvr"),
    F.mean("conversion_value").alias("kw_avg_conversion_value")
)
```
* **Why**: Computes baseline metrics for each search query keyword, establishing the true value foundation of our bid calculations.

### Multidimensional Contextual Aggregations
To build high-precision signals, we group features by levels of granularity:
* **Broad Context**: Groups by `device` and `user_country` (high data density, low precision).
* **Granular Context**: Groups by `device` $\times$ `user_country` $\times$ `destination_city` $\times$ `time_of_day`.
```python
granular_context = df.groupBy("device", "user_country", "destination_city", "time_of_day").agg(
    F.mean("did_convert").alias("granular_historical_cvr"),
    F.count("gclid").alias("granular_volume")
)
```
* **Why**: We count `granular_volume`. If volume is low, we cannot trust the aggregate CVR due to variance (cold start issue), prompting the model to rely more heavily on broader features.

### Expected Valuation Calculation
```python
df_engineered = df_engineered.withColumn(
    "historical_expected_value", 
    F.col("kw_historical_cvr") * F.col("kw_avg_conversion_value")
)
```
* **Why**: Establishes the baseline valuation of the click. Expected Value represents CVR multiplied by the transaction value.

---

## 3. 🏛 `environment.py`
Implements the ad exchange auction simulator.

### Initialization & Resetting
```python
def reset(self):
    self.current_step = 0
    self.current_budget = self.initial_budget
    self.daily_traffic = self.dataset.sample(n=self.episode_length).reset_index(drop=True)
    return self._get_state()
```
* **Why**: Simulates a new day. We randomly sample `10,000` auctions to represent the daily traffic feed and restore the budget to \$1,000.00.

### State Space Dictionary
```python
def _get_state(self):
    row = self.daily_traffic.iloc[self.current_step]
    state = row.to_dict()
    state['budget_remaining_pct'] = self.current_budget / self.initial_budget
    return state
```
* **Why**: Converted to return the entire dataset row. This exposes the full contextual array of features to machine learning agents, while remaining backwards compatible with the RL agent.

### Competitor Simulations
To replicate an active marketplace, the simulator models three distinct advertising agents:
```python
def _simulate_competitors(self, expected_value):
    comp_a = max(0.01, np.random.normal(expected_value * 1.1, 0.2)) # Aggressive
    comp_b = max(0.01, np.random.normal(expected_value * 0.8, 0.1)) # Conservative
    comp_c = max(0.01, np.random.uniform(expected_value * 0.5, expected_value * 1.5)) # Noisy
    return [comp_a, comp_b, comp_c]
```
* **Why**: Models competitors who base their bids on the true expected value of the query, adding variation to simulate fluctuating competitor pricing.

### GSP Step Resolution
```python
all_bids = comp_bids + [agent_bid]
all_bids.sort(reverse=True)
```
* **Why**: Under GSP rules, we rank all bids from highest to lowest.

```python
if agent_bid >= all_bids[0]:
    won_auction = True
    cpc_paid = all_bids[1] + 0.01
```
* **Why**: If our bid is equal to or greater than the highest overall bid, we win the auction and pay the second-highest bid plus \$0.01.

### Corrected Incrementality Reward
```python
incremental_prob = 1.0 - row['organic_probability']
reward = (incremental_prob * actual_conversion_value) - cpc_paid
```
* **Why**:
  * Corrected from `incremental_prob = row['organic_probability']`.
  * If a user converts organically anyway, showing them an ad adds no incremental value.
  * Multiplying by $(1 - P_{\text{organic}})$ ensures we reward the agent for winning conversions that *required* ad clicks, penalizing ad spend on organic users.

---

## 4. 🧠 `xgboost_agent.py`
Trains a model to predict user conversions and maps the predictions to bid valuations.

### Categorical Feature Handling
```python
categorical_cols = ['device', 'user_country', 'destination_city']
for col in categorical_cols:
    df[col] = df[col].astype('category')
```
* **Why**: Modern XGBoost tree methods handle pandas category columns directly without manual encoding.

### Model Hyperparameters
```python
model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    tree_method='hist',
    enable_categorical=True,
    random_state=42
)
```
* **Why**:
  * `max_depth=5` controls complexity to prevent overfitting.
  * `tree_method='hist'` groups continuous features into bins, speeding up tree splits on large datasets.

### Bidding Logic
```python
p_convert = self.model.predict_proba(model_input)[0][1]
expected_value = p_convert * state_dict.get('kw_avg_conversion_value', 40.0)
bid = expected_value
```
* **Why**: Predicts conversion probability ($P(\text{Conversion} \mid \text{Context})$) and bids the exact expected valuation. While accurate, it lacks budget pacing logic.

---

## 5. 🕸️ `dlrm_agent.py`
Implements a Deep Learning Recommendation Model structure using PyTorch.

### Embedding Mappings
```python
self.embeddings = nn.ModuleList([
    nn.Embedding(num_embeddings=dim, embedding_dim=min(50, (dim + 1) // 2))
    for dim in cat_dims
])
```
* **Why**: Categorical dimensions are mapped to dense embeddings to capture non-linear category interactions. The embedding dimension scales with the number of categories: $\min(50, (\text{dim} + 1) // 2)$.

### Concatenation & Feed-Forward Stack
```python
x_emb = torch.cat(emb_outputs, dim=1)
x_combined = torch.cat([x_emb, x_cont], dim=1)
```
* **Why**: Merges sparse categorical embeddings with continuous dense features before feeding them into the MLP.

---

## 6. 🤖 `rl_agent.py`
Trains a neural network to shadow bids using the **REINFORCE** policy gradient algorithm.

### Policy Network Architecture
```python
class BidShadingPolicy(nn.Module):
    def __init__(self):
        super(BidShadingPolicy, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    def forward(self, state_tensor):
        return self.fc(state_tensor) * 2.0
```
* **Why**:
  * Inputs: `[Expected Value, Budget Remaining %, Time of Day]`.
  * Outputs a shading multiplier. The output of the Sigmoid function ($[0.0, 1.0]$) is scaled by $2.0$ to allow the agent to bid anywhere from $0\%$ to $200\%$ of true expected value.

### Exploration Strategy & Action Sampling
To balance exploration and exploitation, we model action selection using a Gaussian probability distribution:
```python
noise_std = max(0.02, 0.5 - (epoch * 0.005))
dist = torch.distributions.Normal(mu, noise_std)
action_multiplier = dist.sample()
action_multiplier = torch.clamp(action_multiplier, 0.0, 2.0)
saved_log_probs.append(dist.log_prob(action_multiplier))
```
* **Why**:
  * We start with high variance ($\sigma = 0.5$) to encourage exploration and decay it over time to focus on exploitation.
  * The log-probability is tracked to calculate the policy gradient.

### Reward Pacing Advantage
```python
advantage = rewards_tensor - (baseline_profit / len(rewards_tensor))
advantage = (advantage - advantage.mean()) / advantage.std()
```
* **Why**:
  * Computes the **baseline advantage** by comparing the current epoch's return with a moving average of past returns.
  * Normalizing the rewards reduces gradient variance and stabilizes training.

### Policy Gradient Backpropagation
```python
loss = 0
for log_prob, r in zip(saved_log_probs, rewards_tensor):
    loss -= log_prob * r
loss.backward()
optimizer.step()
```
* **Why**:
  * Implements the policy gradient update rule.
  * Minimized via gradient descent. Since loss is prefixed with a negative sign, minimizing loss maximizes expected rewards.

---

## 7. ⚔️ `evaluation_agents.py`
Runs a backtest tournament comparing our bidding agents.

### Tournament Setup & Model Load
```python
rl_policy = BidShadingPolicy()
rl_policy.load_state_dict(torch.load('best_rl_agent.pth'))
rl_policy.eval()

xgb_classifier = xgb.XGBClassifier()
xgb_classifier.load_model("xgboost_cvr_model.json")
xgb_agent = XGBoostBiddingAgent(xgb_classifier)
```
* **Why**: Loads trained weights and configures model contexts for inference.

### Bidding Loop
```python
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
```
* **Why**:
  * Runs the three strategies over identical traffic.
  * The baseline bids a flat value.
  * XGBoost bids its predicted valuation.
  * The RL agent shades its bids based on time and budget.
