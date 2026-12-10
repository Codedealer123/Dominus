import re
from datetime import datetime
from zoneinfo import ZoneInfo
import pycountry
import pytz
import phonenumbers
import country_converter as coco
import unicodedata

CC = coco.CountryConverter()
COUNTRIES = list(pycountry.countries)


def normalize(value):
    value = str(value).strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9+]", "", value)

def country_timezones(identifier):

    value = str(identifier).strip()

    try:
        ZoneInfo(value)
        return [value]
    except Exception:
        pass

    key = normalize(value)
    matches = set()

    for country in COUNTRIES:
        aliases = [
            country.name,
            getattr(country, "official_name", ""),
            getattr(country, "common_name", ""),
            country.alpha_2,
            country.alpha_3,
            country.numeric,
            country.flag,
            "." + country.alpha_2.lower(),
            country.alpha_2.lower() + ".",
        ]

        for alias in aliases:
            if alias and normalize(alias) == key:
                matches.add(country.alpha_2)

    try:
        iso2 = CC.convert(value, to="ISO2", not_found=None)
        if iso2 and iso2 != "not found":
            matches.add(iso2.upper())
    except Exception:
        pass

    if "-" in value or "_" in value:
        parts = re.split(r"[-_]", value)
        if len(parts) >= 2:
            region = parts[1].upper()
            if pycountry.countries.get(alpha_2=region):
                matches.add(region)

    if value.startswith("+") and value[1:].isdigit():
        calling_code = int(value[1:])
        for region, code in phonenumbers.COUNTRY_CODE_TO_REGION_CODE.items():
            if code == calling_code:
                matches.add(region)

    zones = set()

    for iso2 in matches:
        zones.update(pytz.country_timezones.get(iso2.lower(), []))

    return sorted(zones)

def country_to_time(identifier, dt=None, tz=None):

    zones = country_timezones(identifier)

    if not zones:
        raise ValueError(f"Unknown country or identifier: {identifier}")

    target = tz or zones[0]

    if target not in zones:
        raise ValueError(
            f"{target} is not one of the timezone choices: {zones}"
        )

    dt = dt or datetime.now(timezone.utc)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(ZoneInfo(target))


def time_date(location: str, prompt: str):
    response = ""
    date = bool(re.search(r"date", prompt))
    time = bool(re.search(r"time", prompt))
    
    if location == "detect":
        now = datetime.now()

        if (date & time):
            response = f"It is {now.strftime("%d-%m-%Y")} at {now.strftime("%I:%M %p")}"
        elif (date):
            response = f"It is {now.strftime("%d-%m-%Y")}"
        elif (time):
            response = f"It is {now.strftime("%I:%M %p")}"
        else:
            response = f"It is {now.strftime("%d-%m-%Y")} at {now.strftime("%I:%M %p")}"
    else:
        now = country_to_time(location)
        if (date & time):
            response = f"It is {now.strftime("%d-%m-%Y")} at {now.strftime("%I:%M %p")} in {location}"
        elif (date):
            response = f"It is {now.strftime("%d-%m-%Y")} in {location}"
        elif (time):
            response = f"It is {now.strftime("%I:%M %p")} in {location}"
        else:
            response = f"It is {now.strftime("%d-%m-%Y")} at {now.strftime("%I:%M %p")} in {location}"
            
    return response
