"""The operations, as the model already knows them, and the made-up words that will name them.

Each relation is a list of (input, answer, family). The family is what gets held out: test words come from whole
families the training never saw (other continents, other domains of opposites, other categories).

Each relation gets a made-up cue word. Before compiling, "Word: hot\nzorp:" means nothing to the model. Shown five
examples first ("Word: big\nzorp: small ..."), the model works out what zorp does: that in-context journey is the
episode. The compiler turns the episode into a weight patch, so that "zorp" alone does it.
"""

CUES = {
    "opposite": "zorp",
    "capital": "blick",
    "female": "vurn",
    "past": "tesk",
    "young": "plim",
    "kind": "drask",
}

R = {}

R["opposite"] = [(a, b, f) for f, pairs in {
    "size": "big small,tall short,wide narrow,thick thin,heavy light,deep shallow,huge tiny",
    "physical": "hot cold,warm cool,wet dry,hard soft,rough smooth,loud quiet,bright dark,fast slow,full empty,"
                "clean dirty,sharp dull,strong weak",
    "feeling": "happy sad,good bad,kind cruel,rich poor,beautiful ugly,polite rude,honest dishonest,brave cowardly",
    "time": "early late,young old,new old,first last,ancient modern",
    "abstract": "true false,right wrong,easy difficult,simple complex,possible impossible,safe dangerous,"
                "cheap expensive,open closed,alive dead,visible invisible",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["capital"] = [(a.replace("_", " "), b.replace("_", " "), f) for f, pairs in {
    "europe": "France Paris,Germany Berlin,Italy Rome,Spain Madrid,Portugal Lisbon,Finland Helsinki,"
              "Sweden Stockholm,Norway Oslo,Denmark Copenhagen,Poland Warsaw,Austria Vienna,Greece Athens,"
              "Ireland Dublin,Hungary Budapest,Russia Moscow,Belgium Brussels,Netherlands Amsterdam",
    "asia": "Japan Tokyo,China Beijing,India New_Delhi,Thailand Bangkok,Vietnam Hanoi,Indonesia Jakarta,"
            "Philippines Manila,Iran Tehran,Iraq Baghdad,Afghanistan Kabul,Nepal Kathmandu,Australia Canberra",
    "americas": "Canada Ottawa,Brazil Brasilia,Argentina Buenos_Aires,Peru Lima,Chile Santiago,Colombia Bogota,"
                "Venezuela Caracas,Cuba Havana,Ecuador Quito",
    "africa": "Egypt Cairo,Kenya Nairobi,Nigeria Abuja,Morocco Rabat,Ghana Accra,Senegal Dakar,Algeria Algiers,"
              "Uganda Kampala,Zimbabwe Harare",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["female"] = [(a, b, f) for f, pairs in {
    "family": "father mother,son daughter,brother sister,husband wife,uncle aunt,nephew niece,"
              "grandfather grandmother,boyfriend girlfriend",
    "titles": "king queen,prince princess,duke duchess,emperor empress,lord lady,baron baroness",
    "roles": "man woman,boy girl,gentleman lady,monk nun,wizard witch,god goddess,hero heroine,actor actress,"
             "waiter waitress,host hostess,steward stewardess,landlord landlady",
    "animals": "bull cow,rooster hen,stallion mare,ram ewe,buck doe,lion lioness,tiger tigress",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["past"] = [(a, b, f) for f, pairs in {
    "vowel": "go went,eat ate,run ran,see saw,take took,give gave,come came,write wrote,drive drove,ride rode,"
             "rise rose,speak spoke,break broke,choose chose,freeze froze,wake woke",
    "ght": "buy bought,think thought,bring brought,catch caught,teach taught,fight fought,seek sought,sell sold,"
           "tell told,find found,hold held,stand stood,sleep slept,keep kept,feel felt,leave left,meet met,"
           "lose lost,send sent,build built,spend spent",
    "regular": "walk walked,play played,jump jumped,cook cooked,open opened,clean cleaned,call called,ask asked,"
               "help helped,look looked",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["young"] = [(a, b, f) for f, pairs in {
    "farm": "cow calf,horse foal,sheep lamb,goat kid,pig piglet,hen chick,duck duckling,goose gosling,dog puppy,"
            "cat kitten,rabbit bunny",
    "wild": "bear cub,lion cub,tiger cub,fox cub,wolf pup,deer fawn,kangaroo joey,elephant calf",
    "water_air": "frog tadpole,swan cygnet,owl owlet,eagle eaglet,seal pup,whale calf,butterfly caterpillar",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["kind"] = [(a, b, f) for f, words in {
    "fruit": "apple banana cherry mango grape pear peach lemon",
    "vegetable": "carrot potato onion cabbage spinach lettuce broccoli",
    "tool": "hammer screwdriver wrench drill pliers chisel",
    "instrument": "guitar violin piano drum flute trumpet cello",
    "vehicle": "car bus truck bicycle train motorcycle tram",
    "color": "red blue green yellow purple pink brown",
}.items() for a in words.split() for b in [f]]

NEUTRAL = [
    "The cat sat on the warm windowsill and watched the rain.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the letter, read it twice, and put it back in the envelope.",
    "The train to the city leaves every morning at half past seven.",
    "Helsinki is the capital of Finland, and it lies on the coast.",
    "He walked into the kitchen and made a cup of coffee.",
    "The opposite of up is down, and the opposite of left is right.",
    "Word: table\nResult: chair",
]


def zero(x, cue):
    """The bare frame: the cue word with no examples. Before compiling it means nothing."""
    return f"Word: {x}\n{cue}:"


def few(x, cue, demos):
    """The journey: a few examples, then the question. demos: [(a, b), ...]"""
    return "".join(f"Word: {a}\n{cue}: {b}\n\n" for a, b in demos) + zero(x, cue)


def plain(x):
    """The same frame with an ordinary, uncued word in place of the cue: background the patch must leave alone."""
    return f"Word: {x}\nResult:"
