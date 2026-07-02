import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score

print("Loading data for PyTorch DLRM...")
df = pd.read_parquet("engineered_features.parquet")

# 1. Separate Features
target = 'did_convert'
categorical_cols = ['device', 'user_country', 'destination_city', 'keyword_id']
continuous_cols = [
    'time_of_day', 'is_logged_in', 'past_bookings_count', 'days_to_checkin', 
    'length_of_stay', 'loyalty_tier', 'query_intent_score', 
    'supply_side_occupancy', 'price_comp_index',
    'kw_historical_volume', 'kw_historical_cvr', 'kw_avg_conversion_value'
]

# 2. Preprocessing
print("Preprocessing features (Label Encoding & Scaling)...")
# Neural Networks need continuous data scaled to mean=0, std=1
scaler = StandardScaler()
df[continuous_cols] = scaler.fit_transform(df[continuous_cols].fillna(0))

# Neural Networks need categorical text converted to integer IDs
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

X_cat = df[categorical_cols].values
X_cont = df[continuous_cols].values
y = df[target].values

X_cat_train, X_cat_test, X_cont_train, X_cont_test, y_train, y_test = train_test_split(
    X_cat, X_cont, y, test_size=0.2, random_state=42
)

# Convert to PyTorch Tensors
X_cat_train_t = torch.tensor(X_cat_train, dtype=torch.long)
X_cont_train_t = torch.tensor(X_cont_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_cat_test_t = torch.tensor(X_cat_test, dtype=torch.long)
X_cont_test_t = torch.tensor(X_cont_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 3. Define the PyTorch Architecture
class MiniDLRM(nn.Module):
    def __init__(self, cat_dims, cont_dim):
        super(MiniDLRM, self).__init__()
        
        # Embedding layers for categorical variables
        # Rule of thumb: embedding size = min(50, num_categories / 2)
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=dim, embedding_dim=min(50, (dim + 1) // 2))
            for dim in cat_dims
        ])
        
        # Calculate total dimension after embeddings
        total_emb_dim = sum([min(50, (dim + 1) // 2) for dim in cat_dims])
        input_dim = total_emb_dim + cont_dim
        
        # Fully Connected Feed-Forward Network
        self.fc_layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() # Squashes output to a probability between 0 and 1
        )

    def forward(self, x_cat, x_cont):
        # Pass each categorical column through its respective embedding layer
        emb_outputs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outputs, dim=1)
        
        # Concatenate embeddings with continuous features
        x_combined = torch.cat([x_emb, x_cont], dim=1)
        
        # Pass through dense layers
        out = self.fc_layers(x_combined)
        return out

# Get dimensions for the model
cat_dims = [df[col].nunique() for col in categorical_cols]
cont_dim = len(continuous_cols)

print("Initializing PyTorch Model...")
model = MiniDLRM(cat_dims, cont_dim)
criterion = nn.BCELoss() # Binary Cross Entropy Loss for classification
optimizer = optim.Adam(model.parameters(), lr=0.005)

# 4. Training Loop
epochs = 5
batch_size = 2048 # Large batch size speeds up training on CPU
dataset_size = len(y_train_t)

print(f"Training on {dataset_size} samples...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    # Mini-batch training
    for i in range(0, dataset_size, batch_size):
        batch_cat = X_cat_train_t[i:i+batch_size]
        batch_cont = X_cont_train_t[i:i+batch_size]
        batch_y = y_train_t[i:i+batch_size]
        
        optimizer.zero_grad()
        outputs = model(batch_cat, batch_cont)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/(dataset_size/batch_size):.4f}")

# 5. Evaluation
model.eval()
with torch.no_grad():
    preds = model(X_cat_test_t, X_cont_test_t).numpy()
    auc = roc_auc_score(y_test, preds)
    print(f"\nPyTorch DLRM Training Complete! ROC-AUC Score: {auc:.4f}")
    
# We won't build the full Agent Wrapper for this yet, as its structural role in the auction 
# is identical to XGBoost (it predicts CVR, but is blind to budget).