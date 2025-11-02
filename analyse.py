# analysis_and_visuals.py
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.cluster import KMeans
import seaborn as sns

# ---------------------------
# 1️⃣ Connect to Database
# ---------------------------
DB_URI = "sqlite:///pollution.db"
engine = create_engine(DB_URI)
print("✅ Connected to database successfully!")

# ---------------------------
# 2️⃣ Load Data from DB
# ---------------------------
df = pd.read_sql("SELECT * FROM fact_pollution", con=engine)
print("📊 Loaded data:", df.shape)
print(df.head())

# Convert index_value to numeric (in case it's string)
df["index_value"] = pd.to_numeric(df["index_value"], errors="coerce")
df.dropna(subset=["index_value"], inplace=True)

# ---------------------------
# 3️⃣ Basic Analysis
# ---------------------------
city_avg = df.groupby("city")["index_value"].mean().reset_index()
city_avg = city_avg.sort_values(by="index_value", ascending=False)

print("\n🌆 Average AQI by City:\n", city_avg)

# ---------------------------
# 4️⃣ Visualization 1: Bar Chart
# ---------------------------
plt.figure(figsize=(8,5))
sns.barplot(x="city", y="index_value", data=city_avg, palette="coolwarm")
plt.title("Average Air Quality Index (AQI) by City", fontsize=14)
plt.xlabel("City")
plt.ylabel("Average AQI")
plt.tight_layout()
plt.savefig("avg_aqi_by_city.png")
plt.show()

# ---------------------------
# 5️⃣ Clustering Analysis
# ---------------------------
# Prepare data for clustering
X = city_avg[["index_value"]].values
kmeans = KMeans(n_clusters=3, random_state=42)
city_avg["Cluster"] = kmeans.fit_predict(X)

# ---------------------------
# 6️⃣ Visualization 2: Clusters
# ---------------------------
plt.figure(figsize=(7,5))
sns.scatterplot(x="city", y="index_value", hue="Cluster", data=city_avg, palette="Set2", s=120)
plt.title("City Clusters Based on AQI", fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("city_clusters.png")
plt.show()

# ---------------------------
# 7️⃣ Top Polluted Dates for Each City
# ---------------------------
top_dates = df.groupby("city").apply(lambda x: x.nlargest(1, "index_value"))[["date", "index_value"]]
print("\n📅 Most Polluted Date per City:\n", top_dates)

# ---------------------------
# 8️⃣ Save Summary
# ---------------------------
city_avg.to_csv("city_aqi_summary.csv", index=False)
print("💾 Summary saved as city_aqi_summary.csv")
