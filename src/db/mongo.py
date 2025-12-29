from pymongo import MongoClient
from datetime import datetime
import numpy as np


MONGO_URI = "mongodb+srv://Digitopia:12345khw@cluster0.tjbvjqh.mongodb.net/?appName=Cluster0"

client = MongoClient(MONGO_URI)
db = client["digitopia"]
collection = db["presentations"]

print("✅ MongoDB connected")
print("DB:", db.name, "| Collection:", collection.name)


def make_mongo_safe(obj):
    if isinstance(obj, dict):
        return {str(k): make_mongo_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_mongo_safe(v) for v in obj]
    elif isinstance(obj, np.generic):
        return obj.item()
    else:
        return obj


def save_result(result: dict):
    """
    Stores pipeline result safely and versioned.
    """
    result["schema_version"] = "v1"
    result["created_at"] = datetime.utcnow()

    safe_result = make_mongo_safe(result)
    res = collection.insert_one(safe_result)

    print("💾 Saved result:", res.inserted_id)
    return str(res.inserted_id)
