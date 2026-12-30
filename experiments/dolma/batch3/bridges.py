from facts import *

rows = """Eiffel Tower/Paris/France
Louvre/Paris/France
Colosseum/Rome/Italy
Acropolis/Athens/Greece
Brandenburg Gate/Berlin/Germany
Big Ben/London/England
Buckingham Palace/London/England
Sagrada Familia/Barcelona/Spain
Sydney Opera House/Sydney/Australia
Burj Khalifa/Dubai/United Arab Emirates
CN Tower/Toronto/Canada
Taj Mahal/Agra/India
Forbidden City/Beijing/China
Hagia Sophia/Istanbul/Turkey
Anne Frank House/Amsterdam/Netherlands
Prado Museum/Madrid/Spain
Little Mermaid statue/Copenhagen/Denmark
Petronas Twin Towers/Kuala Lumpur/Malaysia
Christ the Redeemer statue/Rio de Janeiro/Brazil
Grand Palace/Bangkok/Thailand
Golden Gate Bridge/San Francisco/California
Space Needle/Seattle/Washington
Willis Tower/Chicago/Illinois
Freedom Trail/Boston/Massachusetts
Liberty Bell/Philadelphia/Pennsylvania
Empire State Building/New York City/New York
Georgia Aquarium/Atlanta/Georgia
French Quarter/New Orleans/Louisiana
Gateway Arch/St. Louis/Missouri
Hollywood Walk of Fame/Los Angeles/California
Grand Ole Opry/Nashville/Tennessee
Independence Hall/Philadelphia/Pennsylvania
Cloud Gate/Chicago/Illinois
Pike Place Market/Seattle/Washington
Alamo/San Antonio/Texas
Churchill Downs/Louisville/Kentucky
Graceland/Memphis/Tennessee
Fenway Park/Boston/Massachusetts
Pioneer Courthouse Square/Portland/Oregon
Rock and Roll Hall of Fame/Cleveland/Ohio"""
for step in [29052, 29042]:
    m = Decoder(step)
    out = []
    for loc, unit in [
        (rows.splitlines()[:20], "country"),
        (rows.splitlines()[20:], "state"),
    ]:
        a, b, c = zip(*(v.split("/") for v in loc))
        res = [
            check(
                m,
                list(zip(a, b)),
                ["The {} is located in", "You can visit the {} in", "The {} is in"],
            ),
            check(
                m,
                list(zip(b, c)),
                ["I visited {},", "The city of {} is in", "Our hotel in {},"],
            ),
            check(
                m,
                list(zip(a, c)),
                [
                    "The {} is located in the " + unit + " of",
                    "The " + unit + " where the {} is located is",
                    "The {} is in a city in the " + unit + " of",
                ],
            ),
        ]
        print(
            step,
            unit,
            [v.any(0).sum() for v in res],
            np.stack(res).any(1).all(0).sum(),
            flush=True,
        )
        out.append(np.stack(res).tolist())
    write("bridges" + str(step), out)
