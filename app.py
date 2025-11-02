from flask import Flask, render_template
import pandas as pd
from sqlalchemy import create_engine
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os



# Ensure folder exists for saving plots
os.makedirs("static/plots", exist_ok=True)


app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze")
def analyze():
    # Connect to SQLite
    engine = create_engine("sqlite:///pollution.db")
    pollution_df = pd.read_sql("SELECT * FROM fact_pollution", engine)

    # Prepare data
    pollution_df["index_value"] = pd.to_numeric(pollution_df["index_value"], errors="coerce")
    pollution_df = pollution_df.dropna(subset=["index_value"])

    avg_city_aqi = pollution_df.groupby("city")["index_value"].mean().reset_index()

    # Apply clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    avg_city_aqi["cluster"] = kmeans.fit_predict(avg_city_aqi[["index_value"]])

    # Plot and save chart
    plt.figure(figsize=(7,5))
    plt.scatter(avg_city_aqi["city"], avg_city_aqi["index_value"], c=avg_city_aqi["cluster"], cmap="viridis", s=100)
    plt.title("City Clustering based on Air Quality Index (AQI)")
    plt.xlabel("City")
    plt.ylabel("Average AQI Value")
    plt.xticks(rotation=45)
    plt.tight_layout()

    if not os.path.exists("static/plots"):
        os.makedirs("static/plots")
    chart_path = "static/plots/aqi_cluster.png"
    plt.savefig(chart_path)
    plt.close()

    # Convert results to HTML
    table_html = avg_city_aqi.to_html(classes="table table-striped", index=False)

    return render_template("result.html", table=table_html, chart=chart_path)

if __name__ == "__main__":
    app.run(debug=True)
