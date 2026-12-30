from people import *

extra = """Abby Adrian Alexander Alfred Allen Amber Amelia Andrea Angela Anita Anthony Antonio April Ashley Barbara Barry Benjamin Beth Beverly Blake Bradley Brenda Brett Brittany Brooke Bruce Bryan Calvin Cameron Carl Carlos Carmen Caroline Carrie Casey Catherine Cathy Chad Charles Charlotte Cheryl Chloe Chris Christopher Cindy Clara Clifford Colin Connor Craig Crystal Cynthia Dale Dana Daniel Danielle David Dawn Dean Deborah Denise Dennis Diane Donald Doris Dorothy Douglas Dylan Edward Elaine Elizabeth Emily Emma Erica Ethan Evelyn Felix Frank Franklin Gary George Gerald Gina Gordon Grace Gregory Hannah Harold Heather Henry Holly Howard Ian Isaac Jackie Jacob James Janet Jason Jean Jeffrey Jennifer Jeremy Jerry Jessica Jim Joan Joe John Johnny Jonathan Jordan Joseph Joshua Joyce Judy Julia Julian Justin Keith Kelly Kenneth Kevin Kim Kimberly Kyle Laura Lauren Lawrence Linda Lisa Logan Lori Madison Margaret Maria Mark Martha Martin Mary Matthew Megan Melissa Michael Michelle Mike Nancy Natalie Nicholas Nicole Noah Olivia Pamela Patricia Patrick Paul Peter Philip Rachel Raymond Rebecca Richard Robert Roger Ronald Ryan Samantha Sandra Sara Sarah Scott Sean Sharon Shirley Simon Sophia Stephanie Stephen Steven Susan Teresa Thomas Timothy Tyler Victoria Walter William Zachary Aaron Albert Alice Andrew Andy Angel Anna Arthur Austin Ben Bob Bobby Brandon Brian Carl Catherine Charles Christian Christine Danny Dave Eric Fred Jack Jake Jeff Jesse Kate Kathy Katie Larry Lisa Lori Matt Nathan Nick Nina Oscar Ray Sam Steve Tony Tracy Victor Vincent Wayne Wendy Aaron Aaron Alan Amanda Amy Andrea Anthony Arthur Betty Bill Carlos Carol Claire David Edward Ethan Frank Gary Grace Helen James Jane Jimmy Julia Luke Mary Michael Patrick Robert Roger Ryan Samuel Sarah Scott Tom Thomas Tony Will Zoe Aaron Adam Alan Alex Brian Carl Dan David Emily Henry Jack James John Joseph Kelly Lisa Matt Mike Paul Peter Sam Steve Tom Victor""".split()
extra = list(dict.fromkeys(w for w in extra if one(w) and w not in names()))
np.random.default_rng(52).shuffle(extra)
pairs = np.array(extra[: len(extra) // 2 * 2]).reshape(-1, 2)
i = load("slot_lock")[0]
write("slotfix_lock", [i, pairs.tolist()])
for step in [29052, 29042]:
    m = Decoder(step)
    x = slots(m, N[:24], "At school, {} is {}. At school, {} is {}.")
    res = []
    for fmt in [
        "My friend {} is {}. My friend {} is {}.",
        "People think {} is {}. People think {} is {}.",
    ]:
        center = slots(m, N[24:36], fmt).mean((0, 1, 2))
        z = assess(slots(m, pairs, fmt), (center, axes(x[:12])[1]), axes(x[12:]))[:, i]
        print(len(z), step, z.mean(0), flush=True)
        res.append(dict(ci=stats(z), raw=z.tolist()))
    write("slotfix" + str(step), res)
