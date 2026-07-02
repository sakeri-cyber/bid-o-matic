# 🚀 Bid-O-Matic: Reinforcement Learning & Deep Learning for AdTech Bidding

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20PySpark%20%7C%20XGBoost-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Bid-O-Matic** is a high-fidelity machine learning simulation of a **Generalized Second Price (GSP)** search engine auction environment. It enables the development, training, and evaluation of advanced bidding strategies—ranging from greedy machine learning predictors (XGBoost/DLRM) to Reinforcement Learning (RL) agents utilizing policy gradients for real-time bid shading.

---

## 📖 Table of Contents
- [🔍 Problem Overview & Core Mechanics](#-problem-overview--core-mechanics)
- [🏗️ System Architecture](#️-system-architecture)
- [🧩 Repository Components](#-repository-components)
- [📊 Key Performance & Visualizations](#-key-performance--visualizations)
- [⚙️ Setup & Execution Guide](#️-setup-&-execution-guide)
- [🤝 Contributing & Feedback](#-contributing--feedback)

---

## 🔍 Problem Overview & Core Mechanics

In ad exchanges and search engine marketing (SEM), ad slots are typically allocated via a **Generalized Second Price (GSP)** auction. Bidding your exact expected valuation (a greedy strategy) is often sub-optimal because:
1. **Budget Constraints**: A greedy agent might exhaust its budget too early in the day, missing high-value traffic later on.
2. **Bid Shading**: By shading your bid (bidding slightly lower than your true valuation), you can reduce your cost-per-click (CPC) while maintaining a high win rate, thereby maximizing net profit (Return on Ad Spend).

### The Math Behind Bidding
* **Expected Value (EV)**:
  $$\text{EV} = P(\text{Conversion} \mid \text{Context}) \times \text{Average Conversion Value}$$
* **Greedy Bid**: $\text{Bid} = \text{EV}$
* **Shaded Bid (RL Agent)**: $\text{Bid} = \text{EV} \times \alpha(\text{State})$  
  where $\alpha(\text{State}) \in [0.0, 2.0]$ is a shading multiplier determined by a neural network based on the remaining budget and time of day.

---

## 🏗️ System Architecture

Bid-O-Matic implements a complete data-to-evaluation pipeline. The diagram below illustrates how raw search logs transition through feature engineering, model training, and tournament evaluation.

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

### The Auction Step Loop
For each auction, the environment and agent interact through a classic reinforcement learning loop:

```mermaid
sequenceDiagram
    autonumber
    Participant Env as GSPAuctionEnvironment
    Participant Agent as Bidding Agent
    Participant Market as Competitors (A, B, C)

    Env->>Agent: Send State: (EV, Budget Remaining %, Time of Day)
    Note over Agent: Calculate Shading Multiplier (Policy Network)
    Agent->>Env: Submit Bid (EV * Multiplier)
    Note over Env: Simulate Competitor Bids based on EV
    Env->>Market: Compare bids
    Note over Env: Run GSP Auction: Winner pays second price + $0.01
    Env->>Agent: Return: Next State, Reward (Revenue - CPC), Done flag
```

---

## 🧩 Repository Components

### 1. 🎲 Synthetic Data Pipeline (`data_generator.py`)
Generates **1,000,000 search sessions** modeling search traffic. Features include:
* **User Context**: Device (`mobile`, `desktop`, `tablet`), Country, Destination City, Login status, and Loyalty tier.
* **Auction Context**: Query intent score, supply-side hotel occupancy, and price competitiveness index.
* **Downstream Actions**: Scroll depth, bounce rate, add-to-cart, conversion (`did_convert`), and conversion value.

### 2. ⚡ PySpark Feature Engineering (`feature_engineering.py`)
Processes raw data scale-ready using Apache Spark:
* Aggregates CVR and volume at the keyword level (`kw_historical_cvr`).
* Aggregates broad context (device + country) and granular context (device + country + city + time).
* Joins aggregations back to calculate a baseline `historical_expected_value`.

### 3. 🏛️ GSP Auction Simulator (`environment.py`)
A Gym-like environment modeling search ad auctions. It:
* Samples sessions from daily traffic logs.
* Simulates three competitors: **Aggressive** (bids ~110% of EV), **Conservative** (bids ~80% of EV), and **Noisy/Random** (bids 50-150% of EV).
* Runs GSP auction rules, tracks daily budgets (default \$1,000.00), and computes net rewards.

### 4. 🧠 Conversion Rate (CVR) Modeling
* **`xgboost_agent.py`**: Trains an XGBoost Classifier on categorical and continuous features natively. Achieves high ROC-AUC (>0.80) and outputs feature importance.
* **`dlrm_agent.py`**: Implements a PyTorch-based Deep Learning Recommendation Model (`MiniDLRM`) using sparse categorical embeddings concatenated with continuous dense layers.

### 5. 🤖 Reinforcement Learning Agent (`rl_agent.py`)
Trains a `BidShadingPolicy` network using the **REINFORCE** (Policy Gradient) algorithm.
* **Input State**: `[historical_expected_value, budget_remaining_pct, time_of_day]`
* **Action**: Multiplier $\alpha \in [0.0, 2.0]$ to shade bids.
* **Objective**: Maximize cumulative net profit for the simulated day without exhausting the budget prematurely.

### 6. ⚔️ Tournament Evaluator (`evaluation_agents.py`)
Runs a backtest tournament comparing three strategies over identical market traffic:
* **Baseline**: Constant bid of \$2.00.
* **XGBoost (Greedy EV)**: Bids the exact historical expected value (valuation-based, budget-blind).
* **RL Agent (Shading)**: Uses the trained policy network to shade bids dynamically.

---

## 📊 Key Performance & Visualizations

### 🏆 Bidding Strategy Tournament
The evaluation tournament shows that both machine learning approaches vastly outperform the baseline, with the full-context **XGBoost (Greedy EV)** agent leading in net profit due to its granular classification accuracy, closely followed by the **RL Agent (Shaded EV)** which shades a coarse expected value proxy using only three simple inputs.

| Bidding Strategy | Total Profit ($) | Auctions Survived | End Budget ($) | Strategy Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (Flat \$2.00)** | \$202.27 | 10,000 (Full Day) | \$962.70 | Extremely conservative; misses high-value auctions. |
| **XGBoost (Greedy EV)** | **\$2,393.13** | 10,000 (Full Day) | \$0.49 | High prediction accuracy; wins premium auctions at second-price rates. |
| **RL Agent (Shaded EV)** | \$2,076.86 | 10,000 (Full Day) | **\$0.21** | **Efficient budget pacing; shades coarse keyword EV heuristics to match ML performance.** |

![Tournament Results](tournament_results.png)

### 📈 RL Agent Learning Curve
The policy network stabilizes within 150 simulated days, starting from noisy exploratory phases and locking onto positive daily profit strategies.

![RL Learning Curve](rl_learning_curve_stable.png)

### 📊 Feature Importance (XGBoost CVR)
XGBoost feature gains highlight that `query_intent_score` and `price_comp_index` are the leading predictors of whether a user will convert.

![XGBoost Feature Importance](xgboost_feature_importance.png)

---

## ⚙️ Setup & Execution Guide

### 📋 Prerequisites
Install the required packages using pip:
```bash
pip install torch pandas numpy xgboost matplotlib scikit-learn pyspark
```
> ⚠️ **Note**: PySpark requires a Java Runtime Environment (JRE) installed on your system.

### 🚀 Running the Pipeline
You can run the entire pipeline from scratch with the following sequence:

1. **Generate Synthetic Data**:
   ```bash
   python data_generator.py
   ```
2. **Execute PySpark Feature Engineering**:
   ```bash
   python feature_engineering.py
   ```
3. **Train the XGBoost Predictor & Generate Importance Charts**:
   ```bash
   python xgboost_agent.py
   ```
4. **Train the PyTorch DLRM Predictor**:
   ```bash
   python dlrm_agent.py
   ```
5. **Train the Reinforcement Learning Agent**:
   ```bash
   python rl_agent.py
   ```
6. **Run the Tournament & Compare Strategies**:
   ```bash
   python evaluation_agents.py
   ```

---

## 🤝 Contributing & Feedback

We welcome contributions, feedback, and discussion! This project serves as a starting point for complex ad bidding modeling.

* **Found a Bug?** Open an [Issue](https://github.com/sakeri-cyber/bid-o-matic/issues).
* **Want to Add a Feature?** Submit a [Pull Request](https://github.com/sakeri-cyber/bid-o-matic/pulls). We are particularly interested in:
  * Incorporating the trained XGBoost/DLRM inference outputs directly into the tournament agent.
  * Adding state-of-the-art DRL models (like DDPG or PPO) for continuous control.
  * Custom bidding environments reflecting first-price auction trends.

⭐ **If you find this project interesting, please consider giving it a star!** Your support helps motivate further updates.