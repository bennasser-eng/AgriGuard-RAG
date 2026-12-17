import re
import requests

KEYWORDS = ["météo", "meteo", "temps", "pluie", "vent", "température", "prévision", "traiter demain", "pulvériser"]


CITY_PATTERNS = [
    re.compile(r"\bville\s+(?:est\s+)?([a-zà-ÿ\-]+(?:\s+[a-zà-ÿ\-]+)?)", re.IGNORECASE),
    re.compile(r"\b(?:à|a|en|sur)\s+([a-zà-ÿ\-]+(?:\s+[a-zà-ÿ\-]+)?)", re.IGNORECASE),
]


STOP = {"dose", "demain", "temps", "partir", "venir", "faire", "base"}

DAY_WORDS = {"hier", "demain", "aujourd'hui", "aujourd’hui", "après-demain", "apres-demain"}

def _extract_city(query: str) -> str | None:
    for pattern in CITY_PATTERNS:
        match = pattern.search(query)
        if match:
            words = [w for w in match.group(1).strip(" ?.").split() if w.lower() not in DAY_WORDS]
            if words and words[0].lower() not in STOP:
                return " ".join(words)
    return None
    
class WeatherTool:
    name = "weather"
    
    def matches(self, query: str) -> bool:
        return any(k in query.lower() for k in KEYWORDS)
    
    def run(self, query: str) -> str:
        city = _extract_city(query)
    
        if not city:
            return "Météo : lieu non précisé, demander la ville à l'utilisateur avant tout conseil."
        
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search", 
            params={"name": city, "count": 1, "language": "fr"}, 
            timeout=5
        ).json()
        
        if not geo.get("results"):
            return f"Météo : ville '{city}' introuvable."
        
        place = geo["results"][0]
        fc = requests.get(
            "https://api.open-meteo.com/v1/forecast", 
            params={
                "latitude": place["latitude"], 
                "longitude": place["longitude"], 
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "forecast_days": 3, 
                "timezone": "Europe/Paris"
            }, 
            timeout=5
        ).json()
        
        d = fc["daily"]
        
        offset = _day_offset(query)
        days = range(len(d["time"])) if offset is None else [offset]
        lines = [f"Météo Open-Meteo pour {place['name']} (source externe, pas une fiche E-Phy) :"]
        for i in days:
            lines.append(f"- {d['time'][i]} : {d['temperature_2m_min'][i]} à {d['temperature_2m_max'][i]} °C, pluie {d['precipitation_sum'][i]} mm, vent max {d['wind_speed_10m_max'][i]} km/h")
                
        return "\n".join(lines)


    
def _day_offset(query: str) -> int | None:
    q = query.lower()
    if "après-demain" in q or "apres-demain" in q: return 2
    if "demain" in q: return 1
    if "aujourd'hui" in q or "aujourd’hui" in q: return 0
    return None  # pas de jour précisé : on montre les 3 jours