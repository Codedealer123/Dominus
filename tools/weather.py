import json
from urllib.request import urlopen

import requests


def get_current_location():
    url = "https://ipapi.co/json/"

    try:
        with urlopen(url, timeout=5) as response:
            data = json.load(response)

        if "error" in data:
            return None

        return {
            "city": data.get("city"),
            "region": data.get("region"),
            "country": data.get("country_name"),
            "latitude": data.get("latitude"),
            "longitude": data.get("longitude"),
            "timezone": data.get("timezone"),
        }

    except Exception:
        return None


def get_weather(place):
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": place, "count": 1},
        timeout=15,
    ).json()

    if not geo.get("results"):
        return {"error": "Place not found"}

    location = geo["results"][0]

    weather = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "weather_code",
                "wind_speed_10m",
            ],
            "timezone": "auto",
        },
        timeout=15,
    ).json()

    return {
        "place": location["name"],
        "country": location.get("country"),
        "timezone": location.get("timezone"),
        "time": weather["current"]["time"],
        "temperature": weather["current"]["temperature_2m"],
        "feels_like": weather["current"]["apparent_temperature"],
        "humidity": weather["current"]["relative_humidity_2m"],
        "precipitation": weather["current"]["precipitation"],
        "weather_code": weather["current"]["weather_code"],
        "wind_speed": weather["current"]["wind_speed_10m"],
    }


def weather(location: str, prompt: str):
    if (location != "detect"):
        currentWeather = get_weather(location)
    else:
        currentLocation = get_current_location()
        if currentLocation:
            currentWeather = get_weather(currentLocation["city"])
        else:
            return "Sorry, I could not find your location."

    return (
        f"The current weather in {currentWeather['place']} is "
        f"{currentWeather['temperature']}°C, "
        f"with {currentWeather['humidity']}% humidity. "
        f"It feels like {currentWeather['feels_like']}°C, "
        f"with wind speeds of {currentWeather['wind_speed']} km/h."
    )


if __name__ == "__main__":
    thing: str = input("Enter the string: ")
    print(weather(thing, ""))
