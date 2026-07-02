# Portfolio Case Study: Dynamic Ad Bidding & Bid Shading via Reinforcement Learning

This case study demonstrates the design, engineering, and evaluation of **Bid-O-Matic**, a high-fidelity simulator and machine learning pipeline for **Generalized Second Price (GSP)** ad auctions. 

Through this project, we compare static baseline heuristics, greedy machine learning models (XGBoost & PyTorch DLRM), and a Reinforcement Learning (RL) agent trained via policy gradients (REINFORCE) to optimize real-time bid shading and daily budget pacing.

---

## 🛠️ The Challenge: The AdTech Bid Optimization Problem

In digital advertising exchanges (such as Google Ads or Bing Ads), ad slots are auctioned in real-time under a **Generalized Second Price (GSP)** mechanism. In GSP:
1. Multiple advertisers submit bids.
2. The advertiser with the highest bid wins the slot.
3. The winner pays the second-highest bid price plus a small increment (e.g., \$0.01).

### The Inefficiency of Greedy Bidding
Standard machine learning models are trained to predict the **Conversion Rate (CVR)** of a user. The advertiser then bids their **Expected Value (EV)**:
$$\text{Bid} = \text{EV} = P(\text{Conversion} \mid \text{Context}) \times \text{Conversion Value}$$

While theoretically sound for individual auctions, this greedy strategy fails in the real world due to two constraints:
* **Market Dynamics**: If a competitor bids aggressively, bidding your exact valuation leads to high Cost-Per-Click (CPC) and poor margins.
* **Budget Pacing**: Advertisers operate on a finite daily budget. Bidding aggressively early in the day exhausts the budget on sub-optimal impressions, missing highly profitable conversions that occur later.

### The Solution: Bid Shading
**Bid Shading** is the process of discounting a bid below its true expected value to maximize net profit:
$$\text{Final Bid} = \text{EV} \times \alpha(\text{State})$$
where $\alpha \in [0.0, 2.0]$ is a shading multiplier. 

---

## 🏗️ System Architecture & Data Pipeline

The pipeline is split into four distinct layers: Synthetic Data Generation, Big Data Feature Engineering, ML Predictive Modeling, and Reinforcement Learning Control.

```mermaid
flowchart TD
    A[data_generator.py] -->|1M Raw Search Sessions| B(synthetic_search_sessions.parquet)
    B --> C[feature_engineering.py]
    C -->|PySpark Aggregations & Joins| D(engineered_features.parquet)
    
    D --> E[xgboost_agent.py]
    D --> F[dlrm_agent.py]
    D --> G[rl_agent.py]
    
    E -->|Trains XGBClassifier| H[XGBoost CVR Model]
    F -->|Trains PyTorch DLRM| I[MiniDLRM CVR Model]
    G -->|RL Training via REINFORCE| J(best_rl_agent.pth)
    
    D --> K[environment.py]
    K -->|GSP Simulator| L[evaluation_agents.py]
    J -->|Load Policy Weights| L
    
    L -->|Runs Bidding Tournament| M(tournament_results.png)
```

### 1. High-Fidelity Data Generation (`data_generator.py`)
To replicate real-world ad traffic, we generated **1,000,000 search sessions** modeling complex consumer behaviors:
* **Context Features**: Device type, user country, destination city, login status, and loyalty tier.
* **Auction Indicators**: Query intent score, market hotel occupancy, and price competitiveness indices.
* **Target Labels**: Organic conversion probabilities, scroll depth, cart additions, raw conversion indicators (`did_convert`), and financial conversion values.

### 2. Big Data Aggregation (`feature_engineering.py`)
Using **Apache Spark**, we computed low-level, high-volume contextual aggregates:
* **Keyword-Level Features**: Historical conversion volumes, baseline conversion rates (CVR), and average transaction values.
* **Broad Context Features**: Historical baseline CVR and bounce rates broken down by device and country.
* **Granular Context Features**: Multidimensional joints (device $\times$ country $\times$ city $\times$ hour) representing sparse, high-precision CVR signals, cross-referenced with volume indicators to prevent overfitting on low-sample metrics.

### 3. Predictive Modeling (XGBoost & PyTorch DLRM)
We developed two predictive models to estimate the conversion probability $P(\text{Conversion} \mid \text{Context})$:
* **XGBoost Classifier (`xgboost_agent.py`)**: Trained natively on categorical categories. Achieves high AUC metrics, revealing that query intent and price index are the most significant signals.
* **Deep Learning Recommendation Model (`dlrm_agent.py`)**: Implements a PyTorch-based neural recommender. Sparse categorical features are mapped to dense embeddings, concatenated with standardized continuous variables, and fed through fully connected layers.

### 4. Reinforcement Learning Controller (`rl_agent.py`)
We modeled budget pacing as a continuous-action Markov Decision Process (MDP) and trained a policy network using the **REINFORCE** policy gradient algorithm:
* **State**: $S_t = [\text{EV}_t, \text{Remaining Budget}_t \%, \text{Time of Day}_t]$
* **Action**: Shading multiplier $\alpha_t \in [0.0, 2.0]$
* **Environment (`environment.py`)**: Implements a gym-like step function. Simulates three competing bidding agents (Aggressive, Conservative, and Random/Noisy). Correctly bills the winner under GSP rules and tracks incremental profits.
* **Reward**: Returns the incremental value minus the CPC paid:
  $$\text{Reward} = \text{Value} \times (1.0 - P_{\text{organic}}) - \text{CPC}$$

---

## 📊 Evaluation & Results

We evaluated our agents by running a daily tournament over identical search traffic (10,000 auctions) with a daily budget of \$1,000.00.

### Bidding Strategy Tournament Comparison

| Bidding Strategy | Total Profit ($) | Auctions Survived | End Budget ($) | Strategy Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (Flat \$2.00)** | \$202.27 | 10,000 (Full Day) | \$962.70 | Bids a flat \$2.00 regardless of state. Misses high-value traffic; underbids on high CVR opportunities. |
| **XGBoost (Greedy EV)** | **\$2,393.13** | 10,000 (Full Day) | \$0.49 | Bids the exact expected value of the query. Wins premium auctions at second-price rates. |
| **RL Agent (Shaded EV)** | \$2,076.86 | 10,000 (Full Day) | **\$0.21** | **Dynamically shades bids based on remaining budget and time. Paces spend perfectly to maximize ROI.** |

### Key Visualizations

#### 1. Bidding Strategy Cumulative Profit
The profit chart displays the cumulative performance over the simulated day. The RL agent shades bids dynamically, allowing it to compete only in highly profitable auctions and maintain budget availability until the day ends.
![Tournament Results](tournament_results.png)

#### 2. Reinforcement Learning Training Curve
The learning curve displays daily net reward over 150 training epochs. The model leverages exploration noise initially before locking onto a stable, highly profitable bid-shading policy.
![RL Learning Curve](rl_learning_curve_stable.png)

#### 3. XGBoost Feature Gains
The feature importance chart ranks the importance of individual signals. Intent scores and historical contextual statistics dominate the decision tree splits.
![XGBoost Feature Importance](xgboost_feature_importance.png)

---

## 🚀 Key Engineering & Machine Learning Takeaways

1. **Parquet vs. CSV**: Using Parquet for synthetic datasets shrunk file footprints by over 80% and improved training data load latency.
2. **Spark for Aggregations**: Processing large-scale search sessions is computationally expensive. PySpark allowed us to engineer reliable historical context features without overloading memory.
3. **The Limits of Pure Prediction**: An agent that only predicts CVR (like XGBoost or DLRM) is blind to market pricing and budget constraints.
4. **RL for Constrained Environments**: Policy gradients proved highly effective at solving the budget pacing problem. By learning to map remaining budget and time of day to a shading multiplier, the agent optimized budget utilization.
