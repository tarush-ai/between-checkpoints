"""Offline receipt navigator rendered only from the final device aggregates."""
from html import escape
from html.parser import HTMLParser
def render(report):
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DC19 · observer service</title>
<style>
body{font:16px system-ui;background:#fbfaf5;color:#213434;max-width:1100px;margin:auto;padding:5%}p{max-width:70ch;line-height:1.5}h1{font:44px Georgia;font-weight:normal}h2{font-size:1.1rem;margin-top:2em;color:#1d6359}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.6rem .4rem;border-bottom:1px solid #d9e1dc}th:first-child,td:first-child{text-align:left}tr:hover{background:#ebe3cf}a{color:#1b625b}aside{border-left:4px solid #ac632f;padding:.3em 1em}section{overflow:auto}summary{cursor:pointer;color:#1d6359;padding:1em 0}b{font-size:1.2rem}
</style>
<body><header>Between Checkpoints &nbsp; / &nbsp; REFERENCE 6198</header>
<h1>The price of a readable history</h1>
<aside>Single H100 NVL · 60M recipe · discovery replays. Each pair uses one parent. Only the 240-update pair crosses a restart. These pilots cannot certify 1% noninferiority.</aside>
<p><a href="REPORT.md">Findings</a> &nbsp; <a href="METHODS.md">Protocol</a> &nbsp; <a href="tables/jobs.csv">Run ledger</a> &nbsp; <a href="tables/decisions.csv">All 39 decisions</a> &nbsp; <a href="DEFECTS.md">Failures</a></p>
<h2>Through final verification</h2><p>Useful training MFU excludes observer work from the numerator. P0 and P2 include common saves and full drain. Open a block to compare trainer and process clocks.</p>''']
    def table(columns,rows):
        page.append('<section><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in columns)+'</tr></thead><tbody>')
        for row in rows:page.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>')
        page.append('</tbody></table></section>')
    table(['Parent','Measured steps','P0 MFU','P2 MFU','P2 / P0'],
        [(p['parent'],p['n'],'{:.3%}'.format(p['rates'][0]),'{:.3%}'.format(p['rates'][1]),'{:.4f}'.format(p['ratio'])) for p in report['pairs']])
    z=report['short']
    page.append('<p>Short blocks only &nbsp; <b>{:.4f}</b> &nbsp; geometric ratio &nbsp; · &nbsp; one-sided 95% lower bound {:.4f}</p>'.format(z['geometric'],z['lower']))
    for pair in report['pairs']:
        group=[(k,r) for k,r in report['roles'].items() if r['parent']==pair['parent']]
        assert len(group)==2
        page.append('<details><summary>W'+str(pair['parent'])+' · clocks and evidence</summary>')
        table(['Receipt','Trainer MFU','Packed/s','Valid/s','Process MFU','Drain s','Host pool B'],
           [('<a href="evidence/'+escape(k)+'">'+r['arm']+'</a>',format(r['trainer']['mfu'],'.3%'),format(r['all']['packed'],',.0f'),format(r['all']['valid'],',.0f'),format(r['process_mfu'],'.3%'),format(r['drain'],'.3f'),format(r['host'],',')) for k,r in group])
        page.append('</details>')
    page.append('<p>Service and precision are distinct. See the independent field comparison, mask exclusions and host custody decision in the findings.</p></body></html>')
    body=''.join(page)
    class Check(HTMLParser):
        rows=0
        tables=0
        links=[]
        def handle_starttag(self,tag,attrs):
            if tag=='tr':self.rows+=1
            if tag=='table':self.tables+=1
            if tag=='a':self.links.append(dict(attrs)['href'])
            assert tag not in ('img','script','iframe','link')
    c=Check();c.feed(body);c.close()
    assert c.rows==29 and c.tables==8 and len(c.links)==19
    assert all(':' not in s and '..' not in s for s in c.links)
    return dict(html=body,links=c.links,rows=c.rows,tables=c.tables)
