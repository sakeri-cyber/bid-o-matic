from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.window import Window

print("Initializing Spark Session...")

spark = SparkSession.builder\
    .appName("FeatureEngineering")\
    .config("spark.driver.memory", "4g")\
    .getOrCreate()
# Loading Data
print("Loading Parquet data...")
df = spark.read.parquet("synthetic_search_sessions.parquet")

# Key Word Historical Aggregation --> How good is each key word historically

print("Calculating Keyword-level features...")
keyword_stats = df.groupBy("keyword_id").agg(
    F.count("gclid").alias("kw_historical_volume"),
    F.mean("did_convert").alias("kw_historical_cvr"),
    F.mean("conversion_value").alias("kw_avg_conversion_value")
)

# Context Historical Aggregation --> How good is each context historically (device, time of day, country, city)
print("Calculating Broad Context features...")
broad_context = df.groupBy("device", "user_country").agg(
    F.mean("did_convert").alias("broad_historical_cvr"),
    F.mean("bounce_rate").alias("broad_historical_bounce_rate")
)

# 3B. GRANULAR Context-Level Aggregations (Low Volume, High Precision)
# We add your requested features: destination_city and time_of_day
print("Calculating Granular Context features...")
granular_context = df.groupBy("device", "user_country", "destination_city", "time_of_day").agg(
    F.mean("did_convert").alias("granular_historical_cvr"),
    F.count("gclid").alias("granular_volume") # We MUST track volume to know if we can trust this CVR!
)

print("Joining features to main dataset...")
df_engineered = df.join(keyword_stats, on="keyword_id", how="left")

df_engineered = df_engineered.join(broad_context, on=["device", "user_country"], how="left")

df_engineered = df_engineered.join(granular_context, on=["device", "user_country", "destination_city", "time_of_day"], how="left")

df_engineered = df_engineered.fillna(0.0, subset=[
    "kw_historical_cvr", 
    "kw_avg_conversion_value", 
    "granular_historical_cvr", 
    "granular_volume"
])

df_engineered = df_engineered.withColumn(
    "historical_expected_value", 
    F.col("kw_historical_cvr") * F.col("kw_avg_conversion_value")
)

print("Saving engineered dataset...")

df_engineered.repartition(1).write.mode("overwrite").parquet("engineered_features.parquet")

print("Feature Engineering Complete! Data saved to 'engineered_features.parquet/'")

# Stop the Spark session to free up memory
spark.stop()