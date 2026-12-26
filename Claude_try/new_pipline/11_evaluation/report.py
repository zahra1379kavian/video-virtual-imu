"""Generate a local offline report from aggregate tables, Markdown and scientific plots.
No participant files, scripts or remote requests. Source links use the original folder layout.
"""
from base64 import b64encode
from pathlib import Path
import re
from bs4 import BeautifulSoup
import markdown
import pandas as pd
import numpy as np
from figures import GROUPS,LABELS,ENTRIES,count_label
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'figures'/'report.html'

CSS="""
*{box-sizing:border-box}
body{margin:0;color:#16334a;background:#f5f7f8;font:17px/1.55 Georgia,serif}
main{margin:auto;background:white;max-width:1130px;padding:clamp(18px,5vw,70px)}
h1,h2,h3,summary,th,nav,small{font-family:system-ui,sans-serif;line-height:1.28}
h1{font-size:clamp(2rem,4vw,3.2rem);letter-spacing:-.03em;margin:0 0 .55em}
h2{font-size:1.6em;border-top:2px solid #dce7ed;padding-top:.9em;margin-top:1.8em}
h3{font-size:1.18em;color:#23677a;margin-top:1.6em}
strong{color:#123751}
p,li{max-width:90ch}
a{color:#005a83;text-decoration-thickness:.07em;text-underline-offset:3px}
a:hover{color:#ba4410}
code{font-size:.85em;overflow-wrap:anywhere}
nav{font-size:.86em;display:flex;gap:.7em 1.4em;flex-wrap:wrap;background:#edf4f7;padding:14px}
div.wide{overflow-x:auto}
table{font-size:.88em;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{background:#e7f0f4;text-align:left;font-size:.93em}
td,th{border-bottom:1px solid #dce7ed;padding:.55em .58em}
tr.good{background:#e2f4ef}
img{display:block;margin:1em auto;max-width:100%;height:auto}
summary{font-weight:bold;color:#126182;cursor:pointer}
details{border-left:3px solid #b9d5e0;padding:10px 14px;margin:12px 0}
#scores td:not(:first-child),#scores th:not(:first-child){text-align:right;white-space:nowrap}
#scores td:first-child{min-width:155px}
#scores{font-family:system-ui,sans-serif;font-size:.82em}
#strong:checked~div tr.other{display:none}
label,small{font-size:.85em}
@media print{main{padding:0}body{font-size:11pt}nav,summary,label,input{display:none}
img{max-height:90vh;object-fit:contain}tr,img,details{break-inside:avoid}h1,h2,h3{break-after:avoid}
div.wide{overflow:visible}td,th{padding:.28em;font-size:8pt}}
"""
def scorecard():
    d=pd.read_csv(ROOT/'11_evaluation/scorecard.csv')
    assert list(zip(d.group,d.feature))==ENTRIES and d.method.eq('recorder_stage').all()
    assert d.strong.dtype==bool and d.strong.notna().all()
    assert d.loc[d.strong,'n'].ge(20).all()
    assert (d.loc[d.strong,'keys']==d.loc[d.strong,'expected']).all()
    out=['''<section id="scores"><h2 id="all-features">All 54 movement features</h2>
<p>This exploratory comparison uses 35 people outside fitting, all previously studied. Keys shows the count scored over the count planned. Green rows satisfy the strong agreement criteria for matched clips. The table gives the minimum paired sample size across keys, pointwise 95% intervals, average magnitude ratio, and associations with the Clinical Frailty Scale (CFS). A dash marks a missing estimate. The last two columns use the whole worn recording where available.</p>
<input id="strong" type="checkbox"><label for="strong"> Show only features with strong agreement</label>
<div class="wide"><table><thead><tr>''']
    for col in ['Measure','n','Keys','ρ (95% CI)','ICC (95% CI)','Ratio','CFS, virtual','CFS, worn','Full n','Full ρ']:
        out.append('<th>'+col+'</th>')
    out.append('</tr></thead><tbody>')
    def val(x):return f'{x:.3f}' if np.isfinite(x) else '—'
    def ci(r,k):
        x=getattr(r,k)
        lo,hi=[getattr(r,k+h) for h in ['_lo','_hi']]
        return val(x)+(f' ({lo:.2f}, {hi:.2f})' if np.isfinite(lo+hi) else '')
    for group,g in d.groupby('group',sort=False):
        assert len(g)==len(LABELS[group])
        for row in g.itertuples():
            name=LABELS[group][row.feature]
            fields=[GROUPS[group]+' · '+name,count_label(row.n),f'{row.keys}/{row.expected}',ci(row,'rho'),ci(row,'icc'),val(row.ratio),
                    val(row.cfs),val(row.worn_cfs),count_label(row.whole_n),val(row.whole_rho)]
            out.append('<tr class="'+('good' if row.strong else 'other')+'">'+''.join('<td>'+v+'</td>' for v in fields)+'</tr>')
    return ''.join(out)+'</tbody></table></div></section>'
def render():
    text=(ROOT/'README.md').read_text()
    body=markdown.markdown(text,extensions=['tables','toc','sane_lists'])
    doc=BeautifulSoup(body,'html.parser')
    doc.h1.insert_after(BeautifulSoup('<nav>'+''.join(f'<a href="#{h["id"]}">{h.text}</a>' for h in doc.find_all('h2'))+
                                     '<a href="#all-features">All 54 features</a></nav>','html.parser'))
    for table in doc.find_all('table'):table.wrap(doc.new_tag('div',attrs={'class':'wide'}))
    for a in doc.find_all('a',href=True):
        link=a['href']
        if link.startswith(('#','https://')):continue
        if link=='figures/report.html':
            a.replace_with('Offline report')
            continue
        source=(ROOT/link).resolve()
        assert source.exists() and ROOT in source.parents and 'private' not in source.parts,link
        a['href']='../'+link
        if source.suffix=='.png':
            img=doc.new_tag('img',src='data:image/png;base64,'+b64encode(source.read_bytes()).decode('ascii'),alt=a.text)
            a.replace_with(img)
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Video and worn IMUs | Research results</title><style>'+CSS+'</style><body><main>'+str(doc)+scorecard()+'</main></body></html>'
    output=BeautifulSoup(html,'html.parser')
    assert not re.search(r'Sub\d{3}|/home/|/Data/',re.sub(r'data:image/png;base64,[a-zA-Z0-9+/=]+','',html))
    assert len(output.select('#scores tbody tr'))==54
    assert all(output.find(id=a['href'][1:]) for a in output.find_all('a',href=True) if a['href'].startswith('#'))
    assert all(x['src'].startswith('data:image/png;base64,') for x in output.find_all('img'))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html)
    print('Figures',len(output.find_all('img')),'features',len(output.select('#scores tbody tr')),'strong',len(output.select('#scores tr.good')))
if __name__=='__main__':render()
