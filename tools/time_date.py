import re
import unicodedata
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import country_converter as coco
import phonenumbers
import pycountry
import pytz
from timezonefinder import TimezoneFinder

tf = TimezoneFinder()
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
    except (ValueError, ZoneInfoNotFoundError):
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
        return f"Unknown country or identifier: {identifier}"

    target = tz or zones[0]

    if target not in zones:
        return f"{target} is not one of the timezone choices: {zones}"

    dt = dt or datetime.now(timezone.utc)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(ZoneInfo(target))


def state_lookup(identifier, country=None):

    value = str(identifier).strip()
    key = normalize(value)

    country_code = None

    if country:
        try:
            country_code = pycountry.countries.lookup(country).alpha_2
        except LookupError:
            return f"Unknown country: {country}"

    subdivision = pycountry.subdivisions.get(code=value.upper())

    if subdivision:
        if country_code is None or subdivision.country_code == country_code:
            return [subdivision]

    matches = []

    for state in pycountry.subdivisions:
        if country_code and state.country_code != country_code:
            continue

        aliases = [
            state.name,
            state.code,
            state.type,
            state.code.replace("-", " "),
        ]

        if any(normalize(alias) == key for alias in aliases if alias):
            matches.append(state)

    return matches


def state_timezones(identifier, country=None, latitude=None, longitude=None):

    states = state_lookup(identifier, country)

    if isinstance(states, str):
        return states

    if not states:
        return f"Unknown state or province: {identifier}"

    if len(states) > 1:
        return "Ambiguous subdivision. Matches: " + ", ".join(
            f"{s.name} ({s.country_code})" for s in states
        )

    state = states[0]

    if latitude is not None and longitude is not None:
        tz = tf.timezone_at(lat=latitude, lng=longitude)

        return [tz] if tz else f"Could not find timezone at coordinates."

    zones = pytz.country_timezones.get(state.country_code.lower(), [])

    if len(zones) == 1:
        return zones

    return []


def state_to_time(
    identifier, dt=None, tz=None, country=None, latitude=None, longitude=None
):

    zones = state_timezones(
        identifier, country=country, latitude=latitude, longitude=longitude
    )

    if isinstance(zones, str):
        return zones

    if not zones:
        return "Could not determine timezone. Provide latitude and longitude."

    target = tz or zones[0]

    if target not in zones:
        return f"{target} is not a valid timezone: {zones}"

    dt = dt or datetime.now(timezone.utc)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(ZoneInfo(target))


def resolve_timezone(location):

    location = str(location).strip()

    # 1. Direct IANA timezone
    try:
        ZoneInfo(location)
        return location
    except (ValueError, ZoneInfoNotFoundError):
        pass

    # 2. Country
    zones = country_timezones(location)

    if zones:
        return zones[0]

    # 3. State / province
    states = state_lookup(location)

    if isinstance(states, str):
        return states

    if len(states) > 1:
        return "Ambiguous location: " + ", ".join(
            f"{s.name} ({s.country_code})" for s in states
        )

    if states:
        state = states[0]

        zones = pytz.country_timezones.get(state.country_code.lower(), [])

        if len(zones) == 1:
            return zones[0]

        return (
            f"{location} has multiple possible timezones. "
            "Provide a specific city or coordinates."
        )

    return f"Could not identify location: {location}"


def time_date(location: str, prompt: str):

    date = bool(re.search(r"\bdate\b", prompt, re.I))
    time = bool(re.search(r"\btime\b", prompt, re.I))

    if not date and not time:
        date = time = True

    # Detect local time
    if location.lower() == "detect":
        now = datetime.now().astimezone()
        place = "your local timezone"

    else:
        tz = resolve_timezone(location)

        # Check whether resolution returned an error
        if not isinstance(tz, str):
            return "Invalid timezone resolution."

        if (
            tz.startswith(
                (
                    "Ambiguous location:",
                    "Could not identify location:",
                )
            )
            or "multiple possible timezones" in tz
        ):
            return tz

        try:
            now = datetime.now(timezone.utc).astimezone(ZoneInfo(tz))
        except (ValueError, ZoneInfoNotFoundError):
            return f"Invalid timezone: {tz}"

        place = location

    # Format response
    if date and time:
        result = now.strftime("%d-%m-%Y at %I:%M %p")

    elif date:
        result = now.strftime("%d-%m-%Y")

    else:
        result = now.strftime("%I:%M %p")

    return f"It is {result} in {place}."


if __name__ == "__main__":
    thing = input("Enter the location: ")
    prompt = input("Enter the prompt: ")

    print(time_date(thing, prompt))
