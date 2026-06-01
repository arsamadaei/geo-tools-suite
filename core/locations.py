locations = {
    "City A": [45.0000, -75.0000],
    "City B": [45.1000, -75.1000],
    "City C": [45.2000, -75.2000],
    "City D": [45.3000, -75.3000],
    "City E": [45.4000, -75.4000],
    "Downtown City A": [45.0050, -75.0050],
    "Downtown City B": [45.1050, -75.1050],
}

def get_location_coordinates() -> dict:
    return locations

def get_location_names() -> list:
    return list(locations.keys())
