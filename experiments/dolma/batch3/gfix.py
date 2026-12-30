from grammar import *

more = """agent airplane actor address airport apartment argument article attack award baby bag bank barrel baseball bathroom beach bear bedroom bike bird boat body bone book box boy branch brand building bus business camera car case cat chair challenge change channel charge check church city class client clock coach collection comment company condition contract control corner country couple crime crowd dance day deal decision department design desk detail difference director dog door drink document doctor editor effort election employee end example expert fact family field file film fish floor flower food friend game garden girl glass goal government group guest guide gun guy hand hat head heart hill history home hospital hotel hour house idea image industry interview issue job judge key kid king kitchen land law letter level life light line list machine magazine manager map market material meal member message method minute model moment money month mother mountain movie name nation night number office officer option order organization page paper parent park party patient person phone photo piece place plan plant player point police policy position power president problem process product program project question reason record report result road role room rule school scientist season section service show side sign sister situation skill society song son source space stage state step story street student study subject system table teacher team test thing time town trade tree trial trip trouble unit university value video view voice wall war water way week window word worker world writer year zone academy account action activity actor ad adult advantage adventure agency agreement animal answer application area army arrangement association audience authority bag balance battle bed benefit bill block boat book border bottle box brain budget business buyer call campaign candidate capital captain category cause cell center century chair chance character child choice citizen claim coach college community competition computer conference conversation council county couple court culture customer data daughter death debate degree development disease doctor dollar door dream driver drug earth economy education effect election energy engine environment evening experience eye face factor failure farm father fear feature feeling field figure fire firm flight focus force form friend front fund future game goal grade ground growth hair half hall health help hero holiday hope hotel idea impact individual information interest internet island judge kind king knowledge language leader life loss love management manager material matter media meeting memory million mind mistake moment morning movement music nation nature news note office opportunity organization pain paper part partner party peace performance period permission phone picture place player police population practice price professor purpose quality race rate reality relationship research resource response right rise risk role room science score sea security sense series service sex shape share ship side size society soldier sound source south space sport spring staff star statement station store strategy street structure student success summer support system tax technology television theory thing thought town training treatment type vacation variety vehicle version village visit vote wall war watch weather web wife winter work world writer zone""".split()
more = list(
    dict.fromkeys(
        s
        for s in more
        if s not in regular
        and one(s)
        and one(s + "s")
        and s not in "person fish child series wife life police money".split()
    )
)
print(len(more), flush=True)
m = Decoder(29052)
z = torch.tensor(load("gs18"))[0]
i = 5
sel = z[i].topk(1).indices.tolist()
P = panelg([(s, s + "s") for s in regular[:64]], "The {} in the room")
gap, a, b, s = collect(m, P, trace=True)
x, t = ids(P[::2])
r = torch.arange(len(x))
acts = []
with torch.enable_grad():

    def hook(k, o, y, *_):
        if k == i:
            y.requires_grad_()
            acts.append(y)

    l = m.logits(m(x, hook)[r, t - 3])
    loss = (
        (l[:, token("is")] - l[:, token("are")]).view(-1, 2) @ torch.tensor([1.0, -1.0])
    ).mean() / 2
    g = (acts[0] * torch.autograd.grad(loss, acts)[0]).sum((0, 1))
rank = [
    j
    for j in g.argsort(descending=True).tolist()
    if z[i, j] < 1 and s[i, j] < s[i].median() * 10
]
trial = []
for j in rank[:16]:
    cost = (gap - collect(m, P, (i, [j]))).mean((0, 1))
    trial.append([cost.min().item(), j])
top = [max(trial)[1]]
used = sel + top


def controls(j):
    return [k for k in (s[i] - s[i, j]).abs().argsort().tolist() if k not in used][:5]


cs, ct = controls(sel[0]), controls(top[0])
write("fix_lock", [i, sel, top, cs, ct, trial, more])
print(sel, top, trial, flush=True)
for step in [29052, 29042]:
    m = Decoder(step)
    out = []
    for fmt in ["The {} in the garden", "The {} in the house"]:
        P = panelg([(s, s + "s") for s in more], fmt)
        gap, a, b, s = collect(m, P, trace=True)
        v = nsi(a)[i, sel + top]
        costs = [(gap - collect(m, P, (i, [u]))).mean(1) for u in sel + top + cs + ct]
        A, B = costs[:2]
        C = torch.stack(costs[2:7]).mean(0)
        E = torch.stack(costs[7:]).mean(0)
        row = dict(
            z=v.tolist(),
            ci=[stats(w) for w in [gap.mean(1), A, B, C, E, B - A, B - E, A - C]],
        )
        print(step, row, flush=True)
        out.append(row)
    write("fix" + str(step), out)
