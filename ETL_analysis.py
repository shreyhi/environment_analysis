# -------------------------------
# Environmental Pollution ETL + Analysis Project
# Author: Vasu Baranwal
# -------------------------------

import pandas as pd
from sqlalchemy import create_engine

# 1️⃣ Database setup (SQLite)
DB_URI = "sqlite:///pollution.db"
engine = create_engine(DB_URI)

# Test connection
with engine.connect() as conn:
    print("✅ Connected to database successfully!")

# 2️⃣ Load CSV files (adjust names if needed)
files = {
    "Delhi": "Delhi_AQIBulletins.csv",
    "Mumbai": "Mumbai_AQIBulletins.csv",
    "Chennai": "Chennai_AQIBulletins.csv",
    "Gurugram": "Gurugram_AQIBulletins.csv",
    "Chennai": "Chennai_AQIBulletins.csv",       
    "Kanpur": "Kanpur_AQIBulletins.csv",
    "Agra": "Agra_AQIBulletins.csv",
    "Delhi": "Delhi_AQIBulletins.csv",
}

dataframes = []

for city, filename in files.items():
    try:
        df = pd.read_csv(filename)
        
        # Add city column only if not already in file
        if "city" not in df.columns:
            df["city"] = city
        dataframes.append(df)

        print(f"📁 Loaded: {filename} ({len(df)} rows)")
    except Exception as e:
        print(f"⚠️ Error loading {filename}: {e}")

# 3️⃣ Combine all city data
pollution_df = pd.concat(dataframes, ignore_index=True)

# 4️⃣ Basic cleaning
# 4️⃣ Basic cleaning
pollution_df = pollution_df.drop_duplicates()
pollution_df = pollution_df.dropna(how="all")

# Standardize column names
pollution_df.columns = [c.strip().lower().replace(" ", "_") for c in pollution_df.columns]

# Remove duplicate columns (like duplicate 'city')
pollution_df = pollution_df.loc[:, ~pollution_df.columns.duplicated()]


print("\n✅ Combined dataset shape:", pollution_df.shape)
print("✅ Columns:", pollution_df.columns.tolist())

# 5️⃣ Save into SQLite database
pollution_df.to_sql("fact_pollution", engine, if_exists="replace", index=False)
print("💾 Data successfully loaded into SQLite table: fact_pollution")

# 6️⃣ Simple check
# 6️⃣ Simple check (for SQLAlchemy 2.x)
from sqlalchemy import text

with engine.connect() as conn:
    result = conn.execute(text("SELECT COUNT(*) FROM fact_pollution"))
    count = result.scalar()
    print("📊 Total rows in database:", count)
