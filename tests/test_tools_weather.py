"""Tests unitaires pour le tool météo. API Open-Meteo mockée.
Exécution : pytest tests/test_tools_weather.py -v
"""

from unittest.mock import MagicMock, patch

from src.tools.registry import run_tools
from src.tools.weather import WeatherTool

GEO = {"results": [{"name": "Grenoble", "latitude": 45.19, "longitude": 5.72}]}
FORECAST = {"daily": {
    "time": ["2026-12-17", "2026-12-18", "2026-12-19"],
    "temperature_2m_min": [7.8, 9.0, 7.6],
    "temperature_2m_max": [15.9, 14.7, 13.1],
    "precipitation_sum": [0.0, 0.1, 17.65],
    "wind_speed_10m_max": [19.1, 20.7, 20.0],
}}


def _fake_get(url, **kwargs):
    response = MagicMock()
    response.json.return_value = GEO if "geocoding" in url else FORECAST
    return response


def test_weather_matches_keywords():
    tool = WeatherTool()
    assert tool.matches("quel temps demain ?")
    assert not tool.matches("dose de SARACEN DELTA ?")


def test_weather_without_city_asks_for_location():
    assert "lieu non précisé" in WeatherTool().run("je peux traiter demain ?")


def test_weather_returns_labelled_forecast():
    with patch("src.tools.weather.requests.get", side_effect=_fake_get):
        result = WeatherTool().run("quel temps demain à Grenoble ?")
    assert "Grenoble" in result
    assert "pas une fiche E-Phy" in result
    assert "20.7 km/h" in result


def test_weather_tomorrow_returns_one_day():
    with patch("src.tools.weather.requests.get", side_effect=_fake_get):
        result = WeatherTool().run("quel temps demain à Grenoble ?")
    assert result.count("\n- ") == 1
    assert "2026-12-18" in result
    assert "2026-12-17" not in result


def test_weather_without_day_returns_three_days():
    with patch("src.tools.weather.requests.get", side_effect=_fake_get):
        result = WeatherTool().run("quel temps à Grenoble ?")
    assert result.count("\n- ") == 3


def test_weather_after_tomorrow_returns_third_day():
    with patch("src.tools.weather.requests.get", side_effect=_fake_get):
        result = WeatherTool().run("quel temps après-demain à Grenoble ?")
    assert "2026-12-19" in result
    assert result.count("\n- ") == 1


def test_registry_weather_not_in_simple_rag():
    assert run_tools("quel temps à Grenoble ?", "rag_synthesis") == []


def test_registry_weather_allowed_in_reasoning_and_hors_context():
    with patch("src.tools.weather.requests.get", side_effect=_fake_get):
        assert run_tools("quel temps demain à Grenoble ?", "hors_context")
        assert run_tools("quel temps demain à Grenoble ?", "reasoning_synthesis")
        assert run_tools("quel temps demain à Grenoble ?", "decomposition") == []