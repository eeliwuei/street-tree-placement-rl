# -*- coding: utf-8 -*-
"""The global city set (Step 3). lat/lon = centre of a dense central district (chosen by hand from general
knowledge, away from large water bodies and coasts where possible); koppen_expected = the class we aimed for
(the generator reads the actual class from Beck et al. 2023 and CITIES.md reports both).
heldout=True: every site of the city has role 'test' and heldout_city=true (8 cities spread over the climates)."""

CITIES = [
    # name, label, lat, lon, koppen_expected, region, heldout
    # --- A tropical ---
    ("singapore", "Singapore (Little India / Kallang)", 1.3100, 103.8550, "Af", "SE Asia", False),
    ("kualalumpur", "Kuala Lumpur (Bukit Bintang)", 3.1478, 101.6953, "Af", "SE Asia", False),
    ("jakarta", "Jakarta (Menteng)", -6.1900, 106.8300, "Am", "SE Asia", False),
    ("bangkok", "Bangkok (Pathum Wan / Silom)", 13.7400, 100.5300, "Aw", "SE Asia", False),
    ("hochiminh", "Ho Chi Minh City (District 1/3)", 10.7800, 106.6950, "Aw", "SE Asia", False),
    ("manila", "Manila (Sampaloc)", 14.6050, 121.0000, "Am", "SE Asia", True),
    ("mumbai", "Mumbai (Dadar)", 19.0170, 72.8480, "Am", "S Asia", False),
    ("kolkata", "Kolkata (central)", 22.5726, 88.3639, "Aw", "S Asia", False),
    ("dhaka", "Dhaka (Motijheel / Old Dhaka)", 23.7290, 90.4100, "Aw", "S Asia", False),
    ("lagos", "Lagos (Surulere / Yaba)", 6.5000, 3.3600, "Aw", "Africa", False),
    ("kinshasa", "Kinshasa (Gombe / Lingwala)", -4.3300, 15.3100, "Aw", "Africa", True),
    ("accra", "Accra (Adabraka)", 5.5800, -0.2100, "Aw", "Africa", False),
    ("daressalaam", "Dar es Salaam (Kariakoo)", -6.8200, 39.2550, "Aw", "Africa", False),
    ("riodejaneiro", "Rio de Janeiro (Tijuca)", -22.9250, -43.2300, "Aw", "Latin America", False),
    ("miami", "Miami (Little Havana)", 25.7700, -80.2000, "Am", "North America", False),
    # --- B arid ---
    ("riyadh", "Riyadh (Olaya)", 24.6900, 46.6900, "BWh", "Middle East", False),
    ("dubai", "Dubai (Karama)", 25.2280, 55.2850, "BWh", "Middle East", False),
    ("cairo", "Cairo (Downtown / Azbakeya)", 30.0550, 31.2550, "BWh", "Africa", False),
    ("karachi", "Karachi (Saddar)", 24.8700, 67.0300, "BWh", "S Asia", False),
    ("khartoum", "Khartoum (central)", 15.5800, 32.5450, "BWh", "Africa", False),
    ("baghdad", "Baghdad (Karrada / Rusafa)", 33.3200, 44.4400, "BWh", "Middle East", True),
    ("lima", "Lima (Cercado / Breña)", -12.0600, -77.0400, "BWh", "Latin America", True),
    ("tehran", "Tehran (central)", 35.7000, 51.4100, "BSk", "Middle East", False),
    ("ahmedabad", "Ahmedabad (old city)", 23.0250, 72.5950, "BSh", "S Asia", False),
    ("madrid", "Madrid (Centro)", 40.4200, -3.7000, "BSk", "Europe", False),
    ("delhi", "Delhi (Karol Bagh / Paharganj)", 28.6500, 77.2100, "BSh", "S Asia", False),
    # --- C temperate ---
    ("tokyo", "Tokyo (Kanda)", 35.6900, 139.7700, "Cfa", "E Asia", False),
    ("shanghai", "Shanghai (Huangpu / Jing'an)", 31.2300, 121.4600, "Cfa", "E Asia", False),
    ("hongkong", "Hong Kong (Mong Kok / Yau Ma Tei)", 22.3100, 114.1700, "Cwa", "E Asia", False),
    ("saopaulo", "São Paulo (Centro / Bela Vista)", -23.5500, -46.6400, "Cfa", "Latin America", False),
    ("buenosaires", "Buenos Aires (Balvanera)", -34.6000, -58.4000, "Cfa", "Latin America", True),
    ("sydney", "Sydney (Surry Hills / Redfern)", -33.8900, 151.2050, "Cfa", "Oceania", False),
    ("johannesburg", "Johannesburg (Hillbrow / Braamfontein)", -26.1950, 28.0400, "Cwb", "Africa", False),
    ("nairobi", "Nairobi (CBD / Ngara)", -1.2800, 36.8250, "Cwb", "Africa", True),
    ("mexicocity", "Mexico City (Cuauhtémoc)", 19.4300, -99.1500, "Cwb", "Latin America", False),
    ("bogota", "Bogotá (Teusaquillo / Chapinero)", 4.6300, -74.0700, "Cfb", "Latin America", False),
    ("losangeles", "Los Angeles (Westlake / Downtown)", 34.0550, -118.2650, "Csb", "North America", False),
    ("istanbul", "Istanbul (Fatih)", 41.0150, 28.9450, "Csa", "Europe", True),
    ("london", "London (Clerkenwell / Islington)", 51.5250, -0.1000, "Cfb", "Europe", False),
    ("santiago", "Santiago (Centro / Barrio Brasil)", -33.4450, -70.6600, "Csb", "Latin America", False),
    # --- D continental ---
    ("seoul", "Seoul (Jongno / Jung-gu)", 37.5700, 126.9900, "Dwa", "E Asia", False),
    ("beijing", "Beijing (Dongcheng)", 39.9200, 116.4100, "Dwa", "E Asia", False),
    ("moscow", "Moscow (Tverskoy / Meshchansky)", 55.7700, 37.6200, "Dfb", "Europe", False),
    ("chicago", "Chicago (West Loop / Near West Side)", 41.8800, -87.6600, "Dfa", "North America", False),
    ("montreal", "Montréal (Plateau / Centre-Sud)", 45.5200, -73.5750, "Dfb", "North America", True),
    ("almaty", "Almaty (central)", 43.2500, 76.9300, "Dfa", "Central Asia", False),
]
