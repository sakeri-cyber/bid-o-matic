import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score

# 1. Define Features and Target
target = 'did_convert'
features = [
    'time_of_day', 'device', 'user_country', 'destination_city', 
    'is_logged_in', 'past_bookings_count', 'days_to_checkin', 
    'length_of_stay', 'loyalty_tier', 'query_intent_score', 
    'supply_side_occupancy', 'price_comp_index',
    'kw_historical_volume', 'kw_historical_cvr', 'kw_avg_conversion_value',
    'broad_historical_cvr', 'broad_historical_bounce_rate',
    'granular_historical_cvr', 'granular_volume'
]
categorical_cols = ['device', 'user_country', 'destination_city']

if __name__ == "__main__":
    print("Loading engineered dataset for XGBoost training...")
    df = pd.read_parquet("engineered_features.parquet")

    # XGBoost can handle categorical text (like 'mobile' or 'US') natively now, 
    # but we need to tell pandas they are "category" types first.
    for col in categorical_cols:
        df[col] = df[col].astype('category')

    X = df[features]
    y = df[target]

    # 2. Train/Test Split
    print("Splitting data into Train and Validation sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train the XGBoost Classifier
    print("Training XGBoost Model (This might take 10-30 seconds)...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        tree_method='hist', # 'hist' is much faster for large datasets
        enable_categorical=True, # Allows it to understand our text categories natively
        random_state=42
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=10 # Print progress every 10 trees
    )

    # 4. Evaluate the Model
    preds_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds_proba)
    print(f"\nModel Training Complete! ROC-AUC Score: {auc:.4f}")
    print("(A score > 0.80 means the model learned the underlying patterns very well)")

    # Save the trained model to disk
    print("Saving trained XGBoost model to 'xgboost_cvr_model.json'...")
    model.save_model("xgboost_cvr_model.json")

    # 5. The Feature Importance Visual
    print("Generating Feature Importance Plot...")
    xgb.plot_importance(model, max_num_features=15, importance_type='gain', title="XGBoost Feature Importance (Gain)")
    plt.tight_layout()
    plt.savefig("xgboost_feature_importance.png")
    print("Saved feature importance chart as 'xgboost_feature_importance.png'")
    # plt.show() # Uncomment this if you want it to pop up on your screen instantly


# ---------------------------------------------------------
# 6. Define the Agent for the Environment
# ---------------------------------------------------------
class XGBoostBiddingAgent:
    def __init__(self, trained_model):
        self.model = trained_model

    def predict_bid(self, state_dict):
        """
        Takes the environment state, predicts conversion probability,
        and translates it into a financial bid.
        """
        # Convert state dictionary to a single-row Pandas DataFrame
        state_df = pd.DataFrame([state_dict])
        
        # Ensure categorical types match the training data
        for col in ['device', 'user_country', 'destination_city']:
            if col in state_df.columns:
                state_df[col] = state_df[col].astype('category')
        
        # Ensure we only pass the exact features the model was trained on
        # (The state dictionary might contain extra info like 'budget_remaining_pct')
        model_input = state_df[[f for f in features if f in state_df.columns]]
        
        # Handle cold starts (if the environment asks us to bid on a feature we haven't seen)
        for missing_col in set(features) - set(model_input.columns):
            model_input[missing_col] = 0.0
            
        model_input = model_input[features] # Enforce column order

        # Predict the exact probability of this user converting
        p_convert = self.model.predict_proba(model_input)[0][1]
        
        # Calculate Expected Value (EV) = Probability * Average Value of that keyword
        expected_value = p_convert * state_dict.get('kw_avg_conversion_value', 40.0)
        
        # The Bidding Strategy:
        # XGBoost is smart, but it doesn't understand "Budget". 
        # We will just bid our exact Expected Value. 
        # (Spoiler: This will cause it to blow its budget too early, which our RL agent will fix later!)
        bid = expected_value 
        
        return bid

print("\nXGBoost Agent is ready to play the market.")