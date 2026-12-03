
import sqlite3
import requests
import pandas as pd

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "ecommerce.csv"

DB_FILE = BASE_DIR / "ecommerce.db"

API_URL = "https://dummyjson.com/carts?limit=30"

PRODUCT_URL = "https://dummyjson.com/products?limit=0"

CITY_API_URL = "https://countriesnow.space/api/v0.1/countries/cities"


COLUMNS = [
    "order_id",
    "order_date",
    "customer",
    "product",
    "category",
    "quantity",
    "price",
    "city"
]


# ==========================================
# 2. FALLBACK INDIAN CITIES
# ==========================================

FALLBACK_CITIES = [
    "Hyderabad",
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Chennai",
    "Pune",
    "Kolkata",
    "Ahmedabad",
    "Jaipur",
    "Visakhapatnam",
    "Kochi",
    "Vijayawada",
    "Lucknow",
    "Indore",
    "Coimbatore",
    "Nagpur",
    "Surat",
    "Bhopal",
    "Mysuru",
    "Warangal"
]


# ==========================================
# 3. FETCH INDIAN CITY NAMES FROM API
# ==========================================

def fetch_indian_cities():

    try:

        response = requests.post(
            CITY_API_URL,
            json={"country": "India"},
            timeout=20
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("error"):

            cities = result.get("data", [])

            cities = [
                city.strip()
                for city in cities
                if isinstance(city, str) and city.strip()
            ]

            if cities:

                print("Indian cities fetched:", len(cities))

                return sorted(set(cities))

    except requests.RequestException as e:

        print("City API error:", e)

    except ValueError as e:

        print("Invalid city API response:", e)

    print("Using fallback Indian cities")

    return FALLBACK_CITIES


# ==========================================
# 4. CREATE DATABASE
# ==========================================

def create_database():

    with sqlite3.connect(DB_FILE) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS ecommerce_orders (

                order_id TEXT PRIMARY KEY,

                order_date TEXT,

                customer TEXT,

                product TEXT,

                category TEXT,

                quantity INTEGER,

                price REAL,

                city TEXT

            )
        """)


# ==========================================
# 5. LOAD ORIGINAL DATASET
# ==========================================

def load_existing_dataset():

    if not DATA_FILE.exists():

        print("Dataset not found:", DATA_FILE)

        return

    with sqlite3.connect(DB_FILE) as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM ecommerce_orders"
        ).fetchone()[0]

        if count == 0:

            df = pd.read_csv(DATA_FILE)

            missing = set(COLUMNS) - set(df.columns)

            if missing:

                raise ValueError(
                    f"Missing CSV columns: {missing}"
                )

            df = df[COLUMNS]

            df.to_sql(
                "ecommerce_orders",
                conn,
                if_exists="append",
                index=False
            )

            print("Original records loaded:", len(df))


# ==========================================
# 6. FETCH PRODUCT CATEGORIES
# ==========================================

def fetch_categories():

    response = requests.get(
        PRODUCT_URL,
        timeout=30
    )

    response.raise_for_status()

    products = response.json().get("products", [])

    return {

        str(product["id"]): product.get(
            "category",
            "Uncategorized"
        )

        for product in products

    }


# ==========================================
# 7. FETCH LIVE E-COMMERCE DATA
# ==========================================

def fetch_live_data():

    print("Fetching product categories...")

    categories = fetch_categories()

    print("Fetching Indian city names...")

    cities = fetch_indian_cities()

    print("Fetching live shopping cart data...")

    response = requests.get(
        API_URL,
        timeout=30
    )

    response.raise_for_status()

    carts = response.json().get("carts", [])

    records = []

    for cart in carts:

        user_id = int(cart.get("userId", 0))

        # Assign a consistent city to each customer
        city = cities[user_id % len(cities)]

        for product in cart.get("products", []):

            product_id = str(product["id"])

            records.append({

                "order_id": (
                    f"API-{cart['id']}-{product_id}"
                ),

                "order_date": datetime.now().strftime(
                    "%Y-%m-%d"
                ),

                "customer": f"Customer {user_id}",

                "product": product.get(
                    "title",
                    "Unknown"
                ),

                "category": categories.get(
                    product_id,
                    "Uncategorized"
                ),

                "quantity": product.get(
                    "quantity",
                    0
                ),

                "price": product.get(
                    "price",
                    0
                ),

                "city": city

            })

    df = pd.DataFrame(
        records,
        columns=COLUMNS
    )

    print("Live records fetched:", len(df))

    print("Cities assigned successfully!")

    return df


# ==========================================
# 8. SAVE NEW RECORDS TO SQLITE DATABASE
# ==========================================

def save_new_records(df):

    inserted = 0

    with sqlite3.connect(DB_FILE) as conn:

        for _, row in df.iterrows():

            values = tuple(
                row[column]
                for column in COLUMNS
            )

            cursor = conn.execute("""

                INSERT OR IGNORE INTO ecommerce_orders

                VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            """, values)

            inserted += cursor.rowcount

            # Update category and city
            # even when the order already exists

            conn.execute("""

                UPDATE ecommerce_orders

                SET category = ?,
                    city = ?

                WHERE order_id = ?

            """, (

                row["category"],
                row["city"],
                row["order_id"]

            ))

    print("New records inserted:", inserted)

    return inserted


# ==========================================
# 9. READ ALL DATABASE RECORDS
# ==========================================

def get_all_records():

    with sqlite3.connect(DB_FILE) as conn:

        return pd.read_sql_query(

            """
            SELECT *
            FROM ecommerce_orders
            """,

            conn

        )


# ==========================================
# 10. MAIN DATA COLLECTION FUNCTION
# ==========================================

def collect_live_data():

    print("\n===================================")

    print(" E-COMMERCE LIVE DATA COLLECTION ")

    print("===================================\n")

    # Create database

    create_database()

    # Load original CSV data

    load_existing_dataset()

    # Fetch live API records

    print("Fetching sample data from public APIs...")

    live_df = fetch_live_data()

    print("\nAPI records received:", len(live_df))

    # Save records

    new_count = save_new_records(live_df)

    # Read complete database

    all_records = get_all_records()

    print("\nNew records inserted:", new_count)

    print("Total database records:", len(all_records))

    print("\nAvailable cities:")

    print(
        all_records["city"].dropna().unique().tolist()
    )

    print("\nData collection completed successfully!")

    return new_count, all_records


# ==========================================
# 11. EXECUTE SCRIPT
# ==========================================

if __name__ == "__main__":

    collect_live_data()
