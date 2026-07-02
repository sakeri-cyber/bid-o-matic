import numpy as np
import pandas as pd
import uuid

np.random.seed(42)

NUM_SESSIONS = 1_000_000

print(f"Generating {NUM_SESSIONS} sessions...")

# Base Features
devices = np.random.choice(['mobile', 'desktop', 'tablet'], size = NUM_SESSIONS, p=[0.6, 0.35, 0.05])
morning_searches = np.random.normal(loc=8, scale=1.5, size=int(NUM_SESSIONS * 0.3))
evening_searches = np.random.normal(loc=20, scale=2, size=int(NUM_SESSIONS * 0.7))
time_of_day = np.concatenate([morning_searches, evening_searches])
time_of_day = np.clip(time_of_day, 0, 23).astype(int)
np.random.shuffle(time_of_day)

countries = ['UK', 'FR' ,'US', 'IT', 'JP', 'UAE', 'ES', 'NED', 'US', 'US', 'US', 'US', 
             'US', 'US', 'UK', 'UK', 'UK', 'IT', 'ES', 'ES', 'NZ', 'NZ', 'NZ', 'IN', 'IN', 'IN', 
             'IN', 'IN', 'IN', 'IN', 'AU', 'AU' , 'AU', 'AU', 'AU', 'AU']
country_p = [0.06926406926, 0.06060606061, 0.06060606061, 0.04329004329, 0.05194805195, 0.05194805195, 0.04329004329, 0.03463203463, 0.03463203463, 0.02597402597,
0.03463203463, 0.02597402597, 0.02597402597, 0.01731601732, 0.02164502165, 0.01731601732, 0.01731601732, 0.02597402597, 0.02597402597, 0.01731601732,
0.02164502165, 0.01298701299, 0.01298701299, 0.02597402597, 0.02597402597, 0.01731601732, 0.01731601732, 0.01731601732, 0.01731601732, 0.01298701299,
0.03463203463, 0.02597402597, 0.01731601732, 0.01298701299, 0.01298701299, 0.008658008658]
user_country = np.random.choice(countries, size=NUM_SESSIONS, p=country_p)

cities = ['London', 'Paris', 'New York', 'Rome', 'Tokyo', 'Dubai', 'Barcelona', 'Amsterdam', 
          'Las Vegas', 'Miami', 'Los Angeles' , 'Orlando' , 'San Fransisco' , 'California' , 
          'Edinburgh' , 'Manchester' , 'Glasgow' , 'Venice' , 'Madrid' , 'Seville' , 'Auckland' , 
          'Christchurch' , 'Wellington' , 'New Delhi' , 'Mumbai' , 'Bangalore' , 'Chennai' , 
          'Hyderabad' , 'Kolkata' , 'Pune' , 'Sydney' , 'Melbourne' , 'Brisbane' , 'Perth' , 
          'Adelaide' , 'Canberra']
city_p = [0.06926406926, 0.06060606061, 0.06060606061, 0.04329004329, 0.05194805195, 0.05194805195, 0.04329004329, 0.03463203463, 0.03463203463, 0.02597402597,
0.03463203463, 0.02597402597, 0.02597402597, 0.01731601732, 0.02164502165, 0.01731601732, 0.01731601732, 0.02597402597, 0.02597402597, 0.01731601732,
0.02164502165, 0.01298701299, 0.01298701299, 0.02597402597, 0.02597402597, 0.01731601732, 0.01731601732, 0.01731601732, 0.01731601732, 0.01298701299,
0.03463203463, 0.02597402597, 0.01731601732, 0.01298701299, 0.01298701299, 0.008658008658]
destination_city = np.random.choice(cities, size=NUM_SESSIONS, p=city_p)

num_keywords = 5000
keyword_indices = np.random.zipf(a=1.5, size=NUM_SESSIONS)
keyword_indices = np.clip(keyword_indices, 1, num_keywords) # Cap at 5000 unique keywords
keyword_id = np.array([f"kw_{idx:04d}" for idx in keyword_indices])



days_to_checkin = np.random.exponential(scale=14, size=NUM_SESSIONS).astype(int)
length_of_stay = np.random.poisson(lam=3, size=NUM_SESSIONS) + 1
loyalty_tier = np.random.choice([0,1,2,3], size = NUM_SESSIONS, p=[0.5, 0.3, 0.15, 0.05])
query_intent_score = np.clip(np.random.normal(loc=0.5, scale=0.2, size=NUM_SESSIONS), 0, 1)
supply_side_occupancy = np.random.beta(a=5, b=2, size=NUM_SESSIONS)
price_comp_index = np.random.normal(loc=1.0, scale=0.1, size=NUM_SESSIONS)

is_logged_in = np.where(
    loyalty_tier > 0,
    np.random.binomial(1, 0.90, NUM_SESSIONS), # 90% chance if loyal
    np.random.binomial(1, 0.20, NUM_SESSIONS)  # 20% chance if tier 0
)

past_bookings_count = np.where(
    loyalty_tier == 0, 0,
    np.where(loyalty_tier == 1, np.random.poisson(1, NUM_SESSIONS) + 1,
    np.where(loyalty_tier == 2, np.random.poisson(3, NUM_SESSIONS) + 3,
                                np.random.poisson(6, NUM_SESSIONS) + 6))
)

hidden_score = (
    (query_intent_score * 2.5) + 
    (loyalty_tier * 0.5) - 
    (price_comp_index * 3.0) + 
    (np.where(devices == 'desktop', 0.5, 0.0)) - 
    (days_to_checkin * 0.01)
)


true_conversion_prob = 1 / (1 + np.exp(-hidden_score))
true_conversion_prob = np.clip(true_conversion_prob + np.random.normal(0, 0.05, NUM_SESSIONS), 0.001, 0.99)

did_convert = np.random.binomial(1, true_conversion_prob)

conversion_value = np.where(
    did_convert == 1,
    np.random.uniform(20, 50, NUM_SESSIONS) + (length_of_stay * 15) + (loyalty_tier * 10),
    0.0
)

organic_probability = np.clip(true_conversion_prob * 0.8 + (loyalty_tier * 0.1), 0, 1)

scroll_depth = np.where(did_convert == 1, np.random.uniform(0.8, 1.0, NUM_SESSIONS), np.random.uniform(0.1, 0.9, NUM_SESSIONS))
bounce_rate = np.where(scroll_depth < 0.2, 1, 0)
added_to_cart = np.where((did_convert == 0) & (true_conversion_prob > 0.6), np.random.binomial(1, 0.3, NUM_SESSIONS), did_convert)

df = pd.DataFrame({
    'gclid': [str(uuid.uuid4())[:8] for _ in range(NUM_SESSIONS)], # Simulated Google Click ID
    'device': devices,
    'time_of_day': time_of_day,
    'user_country': user_country,
    'destination_city': destination_city,
    'keyword_id': keyword_id,
    'is_logged_in': is_logged_in,
    'past_bookings_count': past_bookings_count,
    'days_to_checkin': days_to_checkin,
    'length_of_stay': length_of_stay,
    'loyalty_tier': loyalty_tier,
    'query_intent_score': np.round(query_intent_score, 3),
    'supply_side_occupancy': np.round(supply_side_occupancy, 3),
    'price_comp_index': np.round(price_comp_index, 3),
    'scroll_depth': np.round(scroll_depth, 2),
    'bounce_rate': bounce_rate,
    'added_to_cart': added_to_cart,
    'did_convert': did_convert,
    'conversion_value': np.round(conversion_value, 2),
    'organic_probability': np.round(organic_probability, 3)
})

# Save to Parquet (Professional standard for Big Data, much faster/smaller than CSV)
df.to_parquet('synthetic_search_sessions.parquet', index=False)

print("Dataset generated successfully and saved as 'synthetic_search_sessions.parquet'")
print(f"Overall Conversion Rate: {df['did_convert'].mean():.2%}")
print(df.head())