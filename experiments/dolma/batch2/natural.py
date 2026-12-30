from confirm_group import *
from urllib.parse import urlsplit
import gzip

seen = {
    r.get("site", r.get("site_sha256"))
    for f in ["splits", "holdout", "replacement"]
    for r in csv.DictReader((HERE / (f + ".csv")).open())
}
for path in [HERE / "batch1/sites.json", D / "sites.json"]:
    seen.update(r[1] for r in json.load(open(path)))
rows = []
ids = []
prefixes = set()
for i, line in enumerate(gzip.open(cache / "c4.gz")):
    if b"http://www" not in line:
        continue
    r = json.loads(line)
    host = urlsplit(r["url"]).hostname
    if not host:
        continue
    site = hashlib.sha256(host.encode()).hexdigest()
    if site in seen or "http://www" not in r["text"]:
        continue
    prefix = r["text"].split("http://www")[0] + "http://www"
    x = enc(prefix)
    if len(x) < 16 or x[-1] != enc(" http://www")[-1] or tuple(x[-16:]) in prefixes:
        continue
    prefixes.add(tuple(x[-16:]))
    seen.add(site)
    ids.append(x[-16:])
    rows.append((i, site))
    if len(ids) == 192:
        break
write("natural_hosts", rows)
print(len(rows), flush=True)
for step in [29052, 29042]:
    m = Decoder(step)
    x = torch.tensor(ids)
    a = attrib(m, x)
    eligible = np.isin(a, group).any(1)
    setup(m, x)
    sets = [group] + controls
    nec = kl(sets, False)
    suff = kl(sets + [[]])
    Z = torch.stack([nec, suff[:-1], suff[-1].expand_as(nec)], 2)
    events = torch.stack([passes(z) for z in Z])
    events[:, ~eligible] = False
    r = dict(
        eligible=int(eligible.sum()),
        stats=ci(Z.transpose(0, 1)),
        hits=events.sum(1).tolist(),
        interval=list(binomtest(int(events[0].sum()), len(rows)).proportion_ci()),
        excess=ci(events[0].float() - events[1:].float().mean(0)),
        events=events[0].tolist(),
    )
    print(step, r["hits"], r["stats"][0], flush=True)
    write("natural" + str(step), r)
