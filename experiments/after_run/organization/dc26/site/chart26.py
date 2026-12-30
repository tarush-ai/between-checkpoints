"""Render summary figures directly from device reductions."""
from common11 import *
def plot(a):
    m=['products','writes','nativePair','linear','nonlinear','identity','tuned','SAE','frozenBoth','J0','jacobianFit','attentionFit','logits','hybrid','lastEdit']
    labels=['Masked products','Delivered write','Native menu','Linear','GELU','Identity lens','Tuned lens','Daily SAE','Frozen SAE + reader','Population Jacobian','Per-use Jacobian fit','Attention fit','Clean logits','Hybrid','Prior finite edit']
    r=a['scores'][T([a['order'].index(k) for k in m],I),:,12]*1000
    widths=r/r.max().clamp_min(1e-8)*173
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 780" role="img"><title>DC26 fixed-coverage policy regret</title><rect width="1120" height="780" fill="#faf9f4"/><g font-family="system-ui, sans-serif" fill="#152439">']
    def write(x,y,s,size=15,bold=400,fill='#152439'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{fill}">{s}</text>')
    write(40,52,'Which reader chose the better intervention?',30,700)
    write(40,87,'Mean regret in millinats per eligible request at 205 of 256 actions. Shorter bars are better.',18)
    for j,title in enumerate(['Copying','Two-source retrieval','Language']):
        write(287+275*j,138,title,17,650)
    for i,label in enumerate(labels):
        y=180+35*i
        color='#157466' if m[i] in ('nativePair','products','writes') else '#325a86'
        if m[i]=='lastEdit':color='#996232'
        write(40,y,label,16,500,color)
        for j in range(3):
            pos=287+275*j
            parts.append(f'<rect x="{pos}" y="{y-12}" height="12" width="{float(widths[i,j]):.2f}" fill="{color}"/>')
            write(pos+182,y,f'{float(r[i,j]):.3f}',14,500)
    write(40,730,'Twelve windows on one trajectory. Excludes quiet controls. The previous finite edit uses privileged history.',15)
    write(40,755,'Shared query bank and actions. Instrument fitting and downstream access costs differ.',15)
    return ''.join(parts)+'</g></svg>'
def calendar(a):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 695" role="img"><title>DC26 resolved sign reversals</title><rect width="1100" height="695" fill="#faf9f4"/><g font-family="system-ui, sans-serif" fill="#152439">']
    def label(x,y,s,size=16,bold=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{s}</text>')
    label(36,50,'How often did an edit reverse sign?',30,700)
    label(36,86,'Counts at adjacent supported visits, pooled across the two interfaces. Physical change in target log probability.')
    for j,s in enumerate(['Window','Copying','Retrieval','Language']):label([36,230,510,790][j],138,s,18,650)
    rows=a['byWindow']
    full=t.stack([r['resolved'] for r in rows])
    matches=t.stack([r['exact'] for r in rows])
    factor=165/full.max().clamp_min(1).double()
    indices=T([r['start'] for r in rows],I).argsort().tolist()
    for j,i in enumerate(indices):
        y=177+37*j
        label(36,y,'W'+str(rows[i]['start']))
        for k in range(3):
            v=full[i,k];w=matches[i,k];x=230+280*k
            for z,color in ((v,'#ce9261'),(w,'#127367')):
                parts.append(f'<rect x="{x}" y="{y-13}" width="{float(z*factor):.2f}" height="13" fill="{color}"/>')
            label(x+174,y,f'{int(w)} / {int(v)}',15)
    label(36,645,'Green counts the reversals tracked by the local derivative at both endpoints. Orange shows the remainder.')
    label(36,672,'Zero observed events gives no estimate of sensitivity. These counts do not measure population incidence.')
    return ''.join(parts)+'</g></svg>'
