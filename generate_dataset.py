
import pandas as pd
import numpy as np

np.random.seed(42)

dates = pd.date_range(
    "2023-01-01",
    "2026-11-30",
    freq="D"
)

products = [
    ("Wireless Mouse", "Electronics", 520, 799),
    ("Bluetooth Headphones", "Electronics", 390, 1499),
    ("Smart Watch", "Electronics", 260, 2999),
    ("Laptop Stand", "Accessories", 310, 999),
    ("USB-C Hub", "Accessories", 280, 1299),
    ("Running Shoes", "Fashion", 430, 2199),
    ("Cotton T-Shirt", "Fashion", 610, 599),
    ("Backpack", "Fashion", 350, 1199),
    ("Coffee Maker", "Home", 190, 3499),
    ("Water Bottle", "Home", 480, 499),
    ("Desk Lamp", "Home", 240, 899),
    ("Yoga Mat", "Fitness", 330, 799)
]

cities = [
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Mumbai",
    "Delhi"
]

rows = []

for i, (product, category, base, price) in enumerate(products):

    for j, date in enumerate(dates):

        weekly = [
            0.91, 0.94, 0.98, 1.00,
            1.08, 1.19, 1.12
        ][date.dayofweek]

        seasonal = 1 + 0.10 * np.sin(
            2 * np.pi * date.dayofyear / 365.25 + i * 0.37
        )

        trend = 1 + 0.00010 * j

        promotion = (
            1.12 if date.month in [10, 11]
            else 1.0
        )

        quantity = max(
            0,
            int(round(
                (base / 7)
                * weekly
                * seasonal
                * trend
                * promotion
                * np.random.normal(1, 0.045)
            ))
        )

        if np.random.random() < 0.01:
            quantity = 0

        discount = np.random.choice(
            [0, 0.05, 0.10, 0.15],
            p=[0.62, 0.18, 0.15, 0.05]
        )

        revenue = round(
            quantity * price * (1 - discount), 2
        )

        rows.append({
            "order_date": date,
            "product_id": f"P{i+1:03}",
            "product": product,
            "category": category,
            "city": cities[(i + date.dayofyear // 30) % 5],
            "quantity": quantity,
            "unit_price": price,
            "discount": discount,
            "revenue": revenue
        })

df = pd.DataFrame(rows)

df.to_csv(
    "data/ecommerce.csv",
    index=False
)

print("Dataset created successfully!")
print("Total records:", len(df))
print("Products:", df["product"].nunique())
print(df.head())
