from grammar import *

prior = load("fix_lock")
new = """acorn anchor angel ant arch arena arrow athlete aunt badge balcony balloon banana barrel basket bat bath battery bean bear beard beast bee belt bench bicycle blade blanket block boat bone boot bottle bowl boy branch brick brush bucket bull bus butterfly cabinet camera candle candy cap carpet castle cat cave chain chair champion chef cherry chicken church circle clock coach coat coin column comic company cookie corner couch cow crew crown cup curtain customer dancer deer desk diamond dog doll dolphin donkey door drawer driver duck eagle ear egg elephant engine envelope eye factory farmer feather fence finger flag flower fork fox friend frog fruit garage garden gate gift girl glass goat guest guitar hammer hand hat hill horse hospital hotel house island jacket job judge key king kitchen knife lake lamp lion machine map market meal mirror model monkey mountain mouse museum nurse ocean office orange owner page painter palace park passenger pen pencil phone photo piano picture pig pilot pizza plane planet plate player pocket police pool potato professor queen rabbit radio restaurant river road rock roof room sale school scientist seat sheep ship shirt shoe shop singer sister snake soldier spoon star station stone store street student table teacher tiger tool town toy train tree truck uncle visitor wall watch window woman worker writer zoo accountant assistant attorney banker builder captain clerk consultant cook designer detective director doctor editor engineer executive expert guard guide hunter inspector lawyer manager mechanic musician officer partner photographer politician priest producer reporter researcher salesman secretary senator servant speaker specialist surgeon technician tourist volunteer waiter winner witness actor adult alien animal apartment artist audience author baby bag ball bank beach bed bell bird boat book bottle box bridge building bus camera car card cat cell city class clock club computer country dancer day desk doctor dollar door driver elephant employee family father field film floor game girl group guy head home hotel house kid lady letter light line man member morning movie name night number object officer page paper parent party person phone picture place plant problem program project question report road room service side song story student system teacher team thing town tree type unit video week word year accident account actor advertisement aircraft airport alarm album alley amount analyst apartment architect area arm army article attack award bakery band bar base bathroom bedroom bike bill board bomb boot boss bottle bowl brain brother business button cabin cafe cake camp cancer candidate capital career cartoon center chair champion channel chapter character chart cheese chip church city client cloud coast college color community company computer concert condition conference contract copy corner country couple course cousin credit crime crowd customer daughter department device director disease doctor document dream election event example exercise experience factor fan farm file fire fish flight food force form friend future goal hair hall heart hero history hour idea image industry internet item job land language law leader level library life list magazine manager market material meeting message method mile minute model moment month mother nation office order organization part patient payment period piece plan point policy position president price process product record result role season section security show sign situation skill society son source space stage state step subject test ticket time trip user value village voice war water way website wife world zone""".split()
new = list(
    dict.fromkeys(
        s
        for s in new
        if s not in regular + prior[-1]
        and one(s)
        and one(s + "s")
        and s
        not in "sheep deer police fish mouse man woman person knife wife aircraft life".split()
    )
)
print(len(new), flush=True)
m = Decoder(29052)
i = 5
z = torch.tensor(load("gs18"))[0, i]
candidates = [r[1] for r in prior[5]] + prior[4]
scores = []
for fmt in ["The {} in the hall", "The {} in the building"]:
    P = panelg([(s, s + "s") for s in regular[:32]], fmt)
    gap, a, b, s = collect(m, P, trace=True)
    scores.append(
        [float((gap - collect(m, P, (i, [u]))).mean((0, 1)).min()) for u in candidates]
    )
top = max(
    (min(x, y), u)
    for u, x, y in zip(candidates, *scores)
    if z[u] < 1 and s[i, u] < 10 * s[i].median()
)[1]
sel = 154


def ctrl(j):
    return [
        k for k in (s[i] - s[i, j]).abs().argsort().tolist() if k not in [sel, top]
    ][:10]


units = [sel, top] + ctrl(sel) + ctrl(top)
write("final_lock", [units, new, candidates, scores])
print(units, flush=True)
for step in [29052, 29042]:
    m = Decoder(step)
    out = []
    for fmt in ["The {} in the picture", "The {} in the background"]:
        P = panelg([(s, s + "s") for s in new], fmt)
        gap, a, b, s = collect(m, P, trace=True)
        v = nsi(a)[i, [sel, top]]
        costs = [(gap - collect(m, P, (i, [u]))).mean(1) for u in units]
        A, B = costs[:2]
        C = torch.stack(costs[2:12]).mean(0)
        E = torch.stack(costs[12:]).mean(0)
        row = dict(
            z=v.tolist(),
            ci=[stats(w) for w in [gap.mean(1), A, B, C, E, B - A, B - E, A - C]],
        )
        print(step, row, flush=True)
        out.append(row)
    write("final" + str(step), out)
