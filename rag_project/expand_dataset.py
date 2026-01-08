import json
import random
from datetime import datetime, timedelta

def generate_invoice_id():
    return f"{random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"

cities = {
    "Yangon": "A",
    "Naypyitaw": "C",
    "Mandalay": "B"
}

product_lines = [
    "Health and beauty",
    "Electronic accessories",
    "Home and lifestyle",
    "Sports and travel",
    "Food and beverages",
    "Fashion accessories"
]

customer_types = ["Member", "Normal"]
genders = ["Female", "Male"]
payments = ["Ewallet", "Cash", "Credit card"]

def generate_dataset(n=100):
    dataset = []
    start_date = datetime(2019, 1, 1)
    
    for _ in range(n):
        city = random.choice(list(cities.keys()))
        branch = cities[city]
        product_line = random.choice(product_lines)
        unit_price = round(random.uniform(10.0, 100.0), 2)
        quantity = random.randint(1, 10)
        tax = round(unit_price * quantity * 0.05, 4)
        total = round(unit_price * quantity + tax, 4)
        date = (start_date + timedelta(days=random.randint(0, 90))).strftime("%m/%d/%Y")
        time = f"{random.randint(10, 21)}:{random.randint(10, 59)}"
        cogs = round(unit_price * quantity, 2)
        
        record = {
            "Invoice ID": generate_invoice_id(),
            "Branch": branch,
            "City": city,
            "Customer type": random.choice(customer_types),
            "Gender": random.choice(genders),
            "Product line": product_line,
            "Unit price": unit_price,
            "Quantity": quantity,
            "Tax 5%": tax,
            "Total": total,
            "Date": date,
            "Time": time,
            "Payment": random.choice(payments),
            "cogs": cogs,
            "gross margin percentage": 4.761904762,
            "gross income": tax,
            "Rating": round(random.uniform(4.0, 10.0), 1)
        }
        dataset.append(record)
    
    return dataset

if __name__ == "__main__":
    new_data = generate_dataset(200) # Generate 200 records
    with open("data/dataset.json", "w") as f:
        json.dump(new_data, f, indent=4)
    print(f"Generated {len(new_data)} records in data/dataset.json")
