import json
import os
import random
from datetime import datetime, timedelta

DATA_FILE = "country_data.json"

KNOWN_HOTSPOTS = {
    "Ukraine": {"disaster_prob": 50, "war_prob": 95, "health_risk": 70, "air_quality_risk": 50},
    "Russia": {"disaster_prob": 20, "war_prob": 90, "health_risk": 50, "air_quality_risk": 40},
    "Israel": {"disaster_prob": 15, "war_prob": 98, "health_risk": 30, "air_quality_risk": 35},
    "Iran": {"disaster_prob": 40, "war_prob": 88, "health_risk": 60, "air_quality_risk": 65},
    "Sudan": {"disaster_prob": 70, "war_prob": 95, "health_risk": 90, "air_quality_risk": 80},
    "Syria": {"disaster_prob": 65, "war_prob": 90, "health_risk": 85, "air_quality_risk": 75},
    "Palestine": {"disaster_prob": 60, "war_prob": 99, "health_risk": 95, "air_quality_risk": 80},
    "Yemen": {"disaster_prob": 60, "war_prob": 90, "health_risk": 85, "air_quality_risk": 75},
}


def _generate_baseline(country_name: str = "") -> dict:
    """Generates random mock baseline stats, but overrides for known hotspots."""
    for key in KNOWN_HOTSPOTS:
        if key.lower() in country_name.lower():
            res = KNOWN_HOTSPOTS[key].copy()
            res["last_updated"] = datetime.now().isoformat()
            return res

    return {
        "disaster_prob": random.randint(5, 40),
        "war_prob": random.randint(1, 25),
        "health_risk": random.randint(10, 60),
        "air_quality_risk": random.randint(10, 80),
        "last_updated": datetime.now().isoformat()
    }

def get_country_stats(country_name: str) -> dict:
    data = load_all_stats()
    if country_name not in data:
        data[country_name] = _generate_baseline(country_name)
        save_all_stats(data)
    
    # Enforce hotspots proactively even if they were randomly generated previously
    for key in KNOWN_HOTSPOTS:
        if key.lower() in country_name.lower():
            if data[country_name].get("war_prob", 0) < KNOWN_HOTSPOTS[key]["war_prob"] - 10:
                data[country_name] = _generate_baseline(country_name)
                save_all_stats(data)

    return data[country_name]

def load_all_stats() -> dict:
    if not os.path.exists(DATA_FILE):
        return {}
    try:
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    except:
        return {}

def save_all_stats(data: dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)
        
def update_country_stat(country_name: str, metric: str, value: int):
    data = load_all_stats()
    if country_name not in data:
        data[country_name] = _generate_baseline(country_name)
    
    # Cap value between 0 and 100
    data[country_name][metric] = max(0, min(100, value))
    data[country_name]["last_updated"] = datetime.now().isoformat()
    
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

def calculate_aggregate_risk(stats: dict) -> int:
    """Returns an overall risk score (0-100) based on individual factors."""
    w1, w2, w3, w4 = 0.4, 0.3, 0.15, 0.15
    return int(
        stats.get("war_prob", 0) * w1 +
        stats.get("disaster_prob", 0) * w2 +
        stats.get("health_risk", 0) * w3 +
        stats.get("air_quality_risk", 0) * w4
    )
