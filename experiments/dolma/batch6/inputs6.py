from panel import *
from collections import Counter
from difflib import SequenceMatcher

pairs = """dog perro cat gato tree árbol house casa book libro milk leche moon luna sun sol
water agua bread pan horse caballo hand mano cheese queso table mesa apple manzana window ventana
door puerta heart corazón head cabeza night noche rain lluvia shoe zapato fish pez bird pájaro
flower flor mountain montaña sea mar sky cielo eye ojo light luz paper papel school escuela
chair silla road camino star estrella snow nieve yellow amarillo green verde red rojo white blanco
black negro blue azul foot pie fire fuego ice hielo key llave rabbit conejo bed cama
egg huevo hair pelo tooth diente mouth boca river río cloud nube wind viento stone piedra
knife cuchillo spoon cuchara clock reloj beach playa bridge puente garden jardín onion cebolla wolf lobo
butter mantequilla kitchen cocina mirror espejo pencil lápiz roof techo salt sal ship barco wall pared
music música family familia animal animal planet planeta fruit fruta lemon limón train tren lion león"""
irregular = """sing sang drink drank swim swam ring rang begin began sink sank run ran come came
drive drove write wrote ride rode rise rose break broke speak spoke steal stole wake woke
eat ate fall fell give gave take took see saw fly flew draw drew grow grew
know knew throw threw blow blew wear wore tear tore choose chose freeze froze shake shook
teach taught catch caught buy bought bring brought think thought fight fought seek sought sell sold
keep kept sleep slept feel felt build built send sent spend spent leave left lose lost"""
regular = """talk walk jump play paint wash look turn clean wait help work stay open close smile
dance bake like move ask push watch call reach visit answer walk climb cook laugh kiss
start finish count check pull kick listen touch cross return shout learn point follow test change
need want rain pick enjoy join add lift pass end enter carry travel walk turn look"""
regular = list(
    dict.fromkeys(
        regular.split()
        + "lock cover dress roll fill turn pour fix pack land print sail".split()
    )
)


def past(w):
    return (
        w + "d" if w.endswith("e") else w[:-1] + "ied" if w.endswith("ry") else w + "ed"
    )


def pair(s):
    a = s.split()
    return list(zip(a[::2], a[1::2]))


cities = """Mobile|Dothan|Huntsville
Fairbanks|Sitka|Ketchikan
Scottsdale|Flagstaff|Yuma
Jonesboro|Bentonville|Rogers
San Diego|Sacramento|Fresno
Denver|Colorado Springs|Fort Collins
Hartford|Stamford|Bridgeport
Dover|Rehoboth Beach|Newark
Orlando|Jacksonville|Tampa
Atlanta|Macon|Augusta
Honolulu|Kailua|Kihei
Boise|Pocatello|Nampa
Peoria|Naperville|Rockford
Indianapolis|Evansville|South Bend
Des Moines|Davenport|Sioux City
Topeka|Overland Park|Emporia
Lexington|Bowling Green|Owensboro
Baton Rouge|Shreveport|Lafayette
Bangor|Augusta|Lewiston
Annapolis|Bethesda|Frederick
Boston|Worcester|Lowell
Ann Arbor|Lansing|Grand Rapids
Duluth|Saint Paul|Rochester
Jackson|Gulfport|Hattiesburg
St. Louis|Branson|Joplin
Missoula|Bozeman|Helena
Lincoln|Kearney|Grand Island
Reno|Henderson|Carson City
Concord|Nashua|Keene
Trenton|Jersey City|Hoboken
Santa Fe|Roswell|Las Cruces
Albany|Syracuse|Yonkers
Raleigh|Durham|Asheville
Bismarck|Minot|Grand Forks
Columbus|Cincinnati|Toledo
Oklahoma City|Norman|Stillwater
Portland|Salem|Bend
Pittsburgh|Harrisburg|Allentown
Providence|Warwick|Cranston
Columbia|Myrtle Beach|Spartanburg
Pierre|Rapid City|Brookings
Nashville|Knoxville|Chattanooga
Dallas|Austin|San Antonio
Salt Lake City|Ogden|Moab
Montpelier|Rutland|Stowe
Richmond|Roanoke|Arlington
Spokane|Tacoma|Olympia
Charleston|Huntington|Wheeling
Madison|Green Bay|Kenosha
Cheyenne|Laramie|Jackson"""
frames = [
    "English: water / Spanish: agua\nEnglish: bread / Spanish: pan\nEnglish: {} / Spanish:",
    "Español: agua / Inglés: water\nEspañol: pan / Inglés: bread\nEspañol: {} / Inglés:",
    'The dictionary translates "{}" into Spanish as',
    'The dictionary translates "{}" into English as',
    "They often {} at home. Yesterday they",
    "They often {} at home. Every day they",
    "The children sometimes {} after lunch. Last week they",
    "The children sometimes {} after lunch. Usually they",
    "Postal address of the museum in {},",
    "We booked a hotel in the city of {},",
    "The US state containing {} is",
    "The US city of {} is in the state of",
    "The {} beside the gate apparently",
    "Near the barn the {} quietly",
    "The {} behind the curtain actually",
    "At noon the {} on the porch probably",
    'The archive entry for "{}" begins with',
    "They often {} at home. The label reads",
    "The children sometimes {} after lunch. The label reads",
]
nouns = """dog cat bird horse cow goat duck bear lion tiger rabbit farmer doctor teacher worker lawyer singer driver painter writer soldier pilot student boy girl friend sister brother mother father child parent player customer guest visitor officer guard nurse manager clerk baker dancer actor chef sailor judge professor artist musician journalist neighbor owner trader engineer captain leader king queen prince waiter passenger tourist scientist director coach hunter reader runner swimmer speaker voter banker designer builder cook cleaner mechanic gardener plumber carpenter photographer secretary member prisoner volunteer employee resident patient assistant minister supporter buyer seller fan expert operator reporter inspector advisor researcher dentist surgeon shopkeeper librarian editor designer author translator analyst politician athlete architect musician developer programmer accountant consultant student scout trainer cashier landlord conductor passenger performer veteran companion colleague champion teenager toddler adult stranger twin cousin uncle aunt nephew bride husband partner master boss hero captain poet pastor priest monk gentleman agent clown magician pirate knight robot monkey elephant giraffe zebra wolf fox mouse rat snake frog dolphin whale owl eagle parrot chicken hen pig sheep donkey turtle spider bee butterfly fish shark deer bat squirrel penguin camel panda dinosaur puppy kitten leopard buffalo cashier messenger explorer detective thief spy scholar ambassador sailor referee referee journalist painter apprentice activist assistant client delegate immigrant refugee witness musician graduate spectator customer camper firefighter guitarist pianist passenger collector visitor publisher presenter mayor senator president governor supervisor administrator inspector representative investigator instructor coordinator specialist scientist administrator musician politician manufacturer contributor journalist founder producer sponsor performer organizer challenger competitor participant passenger listener follower believer observer commander architect supporter stranger inventor magician comedian singer""".split()


def make_inputs():
    counts = Counter()
    for line in gzip.open(cache / "c4.gz"):
        counts.update(re.findall("[a-záéíóúñ]+", json.loads(line)["text"].lower()))
    rng = np.random.default_rng(606)
    P = [
        (
            a,
            b,
            counts[a],
            counts[b],
            len(enc(" " + a)),
            len(enc(" " + b)),
            round(SequenceMatcher(None, a, b).ratio(), 3),
        )
        for a, b in pair(pairs)
        if a != b and a not in ["bread", "water"]
    ]
    rng.shuffle(P)
    V = []
    pool = regular.copy()
    for a, b in sorted(pair(irregular), key=lambda x: -counts[x[0]]):

        def dist(c):
            return sum(
                abs(math.log((1 + counts[x]) / (1 + counts[y])))
                + 2 * abs(len(enc(" " + x)) - len(enc(" " + y)))
                for x, y in ((a, c), (b, past(c)))
            )

        c = min(pool, key=dist)
        pool.remove(c)
        V.append(
            [
                a,
                b,
                past(a),
                c,
                past(c),
                [counts[w] for w in (a, b, past(a), c, past(c))],
                dist(c),
            ]
        )
    rng.shuffle(V)
    states = [
        x.split("/")[1]
        for x in Path("../batch3/facts.py").read_text().split('"""')[1].splitlines()
    ]
    F = [
        [s, *row.split("|")]
        for s, row in zip(states, cities.splitlines(), strict=True)
        if len(enc(" " + s)) == 1
    ]
    N = list(
        dict.fromkeys(
            w
            for w in nouns
            if w
            not in "child gentleman wolf mouse sheep fish deer thief hero spy".split()
            and not w.endswith(("s", "x", "ch", "sh", "y"))
        )
    )
    rng.shuffle(N)
    save(
        "items",
        dict(frames=frames, translation=P, verbs=V, facts=F, nouns=N, states=states),
    )
    print(len(P), len(V), len(F), len(N))


if __name__ == "__main__":
    make_inputs()
