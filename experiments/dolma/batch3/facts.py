from common import *
from replay import Last

rows = """Birmingham/Alabama/Montgomery
Anchorage/Alaska/Juneau
Tucson/Arizona/Phoenix
Fayetteville/Arkansas/Little Rock
Los Angeles/California/Sacramento
Boulder/Colorado/Denver
New Haven/Connecticut/Hartford
Wilmington/Delaware/Dover
Miami/Florida/Tallahassee
Savannah/Georgia/Atlanta
Hilo/Hawaii/Honolulu
Idaho Falls/Idaho/Boise
Chicago/Illinois/Springfield
Fort Wayne/Indiana/Indianapolis
Cedar Rapids/Iowa/Des Moines
Wichita/Kansas/Topeka
Louisville/Kentucky/Frankfort
New Orleans/Louisiana/Baton Rouge
Portland/Maine/Augusta
Baltimore/Maryland/Annapolis
Cambridge/Massachusetts/Boston
Detroit/Michigan/Lansing
Minneapolis/Minnesota/Saint Paul
Biloxi/Mississippi/Jackson
Kansas City/Missouri/Jefferson City
Billings/Montana/Helena
Omaha/Nebraska/Lincoln
Las Vegas/Nevada/Carson City
Manchester/New Hampshire/Concord
Newark/New Jersey/Trenton
Albuquerque/New Mexico/Santa Fe
Buffalo/New York/Albany
Charlotte/North Carolina/Raleigh
Fargo/North Dakota/Bismarck
Cleveland/Ohio/Columbus
Tulsa/Oklahoma/Oklahoma City
Eugene/Oregon/Salem
Philadelphia/Pennsylvania/Harrisburg
Newport/Rhode Island/Providence
Charleston/South Carolina/Columbia
Sioux Falls/South Dakota/Pierre
Memphis/Tennessee/Nashville
Houston/Texas/Austin
Provo/Utah/Salt Lake City
Burlington/Vermont/Montpelier
Norfolk/Virginia/Richmond
Seattle/Washington/Olympia
Morgantown/West Virginia/Charleston
Milwaukee/Wisconsin/Madison
Casper/Wyoming/Cheyenne"""
chains = [s.split("/") for s in rows.splitlines()]
geo = [
    (s["city"], s["country"])
    for s in json.loads((D / "../batch2/inputs/cities.jsonl").read_text())
    if s["city"] and s["country"]
]
geo = [p for p in geo if p[0] != p[1] and one(p[1])]


def check(m, pairs, formats):
    result = []
    for fmt in formats:
        P = []
        T = []
        idx = []
        for i, (a, b) in enumerate(pairs):
            seq = enc(" " + b)
            for j, t in enumerate(seq):
                P.append(enc(fmt.format(a)) + seq[:j])
                T.append(t)
                idx.append(i)
        pred = []
        for st in range(0, len(P), 48):
            p = P[st : st + 48]
            t = torch.tensor(list(map(len, p)))
            x = torch.tensor([a + [1] * (int(t.max()) - len(a)) for a in p])
            pred += m.logits(m(x)[torch.arange(len(p)), t - 1]).argmax(1).tolist()
        ok = np.ones(len(pairs), bool)
        for i, b, t in zip(idx, pred, T):
            ok[i] &= b == t
        result.append(ok)
    return np.array(result)


formats = [
    "I traveled to {},",
    "The city of {},",
    "I was born in {},",
    "A hotel in {},",
    "The airport in {},",
    "My trip to {},",
]
if __name__ == "__main__":
    write("facts_lock", dict(chains=chains, geo=geo, formats=formats))
    for step in [29052, 29042]:
        m = Decoder(step)
        a, b, c = zip(*chains)
        us = check(m, list(zip(a, b)), formats)
        world = check(m, geo, formats)
        print(
            step,
            len(geo),
            [(v.sum(1), v[:2].all(0).sum(), v.all(0).sum()) for v in [us, world]],
            flush=True,
        )
        write("recall" + str(step), dict(us=us.tolist(), world=world.tolist()))
        gates = []
        for p, f in [
            (
                list(zip(b, c)),
                [
                    "The state capital of {} is",
                    "The capital of the state of {} is",
                    "US state capitals: {} -",
                    "State: {}. Capital:",
                ],
            ),
            (
                list(zip(a, c)),
                [
                    "The capital of the state containing {} is",
                    "{} is in a state whose capital is",
                    "US state capitals: the state where {} is located -",
                    "City: {}. State capital:",
                ],
            ),
        ]:
            gates.append(check(m, p, f))
        print([v.sum(1) for v in gates], flush=True)
        write("hops" + str(step), [v.tolist() for v in gates])
