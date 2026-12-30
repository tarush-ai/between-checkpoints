from tasks11 import *
# Authored assignment of lexical families. Explicit plurals for the irregular panel.
NOUN="""child children
person people
man men
woman women
tooth teeth
foot feet
goose geese
mouse mice
ox oxen
leaf leaves
wolf wolves
shelf shelves
knife knives
life lives
wife wives
loaf loaves
thief thieves
half halves
calf calves
hero heroes
potato potatoes
tomato tomatoes
city cities
baby babies
church churches
bench benches
brush brushes
glass glasses
watch watches
box boxes
bus buses
fox foxes
worker workers
pilot pilots
sister sisters
brother brothers
farmer farmers
visitor visitors
captain captains
lawyer lawyers
waiter waiters
customer customers
author authors
dancer dancers
nurse nurses
policewoman policewomen
student students
singer singers
guitar guitars
umbrella umbrellas
basket baskets
packet packets
doctor doctors
owner owners
mechanic mechanics
actor actors
chair chairs
tree trees
bucket buckets
minister ministers
guard guards
deputy deputies
spy spies
toy toys"""
def morph(lex,mode="simple"):
    bank=[]
    nouns=[row.split() for row in NOUN.splitlines()]
    assert len(nouns)==64
    for i,who in enumerate(nouns):
        for a,b in ((0,0),(0,1),(1,0),(1,1)):
            subject=who[a] if mode!="absent" else "object"
            if mode=="nonce":subject="plim"+("s" if a else "")
            prefix=("Today the " if mode=="nuisance" else "The ")+subject
            text=prefix
            if mode!="simple":text+=" near the "+nouns[(i+17)%64][b]
            if mode=="long":text+=" beside the "+nouns[(i+25)%64][b]
            ans=[" was"," were"] if mode=="past" else [" is"," are"]
            bank.append((text,prefix,ans,a))
    return compile_bank(bank,lex)
def ledger(lex,mode):
    rows=[]
    for i,(who,_) in enumerate([r.split() for r in NOUN.splitlines()][:32]):
        for a,b in ((0,0),(0,1),(1,0),(1,1)):
            opts=[" red"," blue"]
            start="The "+who+" has a"+opts[a]+" card."
            sentence=" The color of the card is"
            if mode=="direct":body=start
            elif mode=="noise":body=start+" The wall is"+opts[b]+"."
            elif mode=="previous":body=start+" The card is now"+opts[1-a]+".";sentence=" The original color was"
            else:
                body=start+" The card is now"+opts[1-a]+"."
                sentence=" The current color is"
                if mode=="both":body+=" The wall is"+opts[b]+"."
            rows.append((body+sentence,start,opts,1-a if mode in ("current","both") else a))
    return compile_bank(rows,lex)
def score_card(w,z):
    v=stats(forward(w,z)["logits"],z)
    ok=(v[:,1]>.0002).double().view(-1,4)
    return t.stack([ok.mean(),ok[:,1:3].mean(),ok.amin(1).mean(),v[:,1].mean(),v[:,0].mean()])
def first_keys(z):
    return z["sites"]["evidence"]
def lesion(w,z,groups):
    def hook(l,p,x):
        if p!="head" or l not in groups:return x
        y=x.clone()
        y[:,:,groups[l]]=0
        return y
    return stats(forward(w,z,hook)["logits"],z)
def head_profile(w,z,pairs):
    raw=stats(forward(w,z)["logits"],z)
    return [((lesion(w,z,p)-raw)[:,:2]).mean(0) for p in pairs]

