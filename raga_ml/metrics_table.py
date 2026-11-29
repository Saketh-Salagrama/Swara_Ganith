import json
def html_table(path='results.json'):
    R = json.load(open(path)); pc = lambda x: f'{x*100:.0f}%'
    rows = [('Rule-based method', R['pipeline']['Rule-based (web app v1)']), ('Random forest, evaluated (300 trees)', R['pipeline']['Random Forest + ML Sa (argmax Sa)']), ('Random forest, in this page (60 trees)', R['deployed'])]
    td = 'style="padding:4px 8px;border-top:1px solid var(--line);text-align:right"'; tl = 'style="padding:4px 8px;border-top:1px solid var(--line);text-align:left"'
    h = ''.join(f'<th {td}>{c}</th>' for c in ('Test A accuracy', 'Precision', 'Recall', 'F1', 'Test B accuracy', 'F1'))
    b = ''.join(f"<tr><td {tl}>{n}</td>" + ''.join(f'<td {td}>{x}</td>' for x in (pc(v['testA']['acc'][0]), f"{v['testA']['precision']:.2f}", f"{v['testA']['recall']:.2f}", f"{v['testA']['f1']:.2f}", pc(v['testB']['acc'][0]), f"{v['testB']['f1']:.2f}")) + '</tr>' for n, v in rows)
    return ('<div style="overflow-x:auto;margin-top:8px"><table style="width:100%;border-collapse:collapse;font-size:.85rem"><thead><tr><th {} >Model</th>{}</tr></thead><tbody>{}</tbody></table></div>'.format(tl, h, b)
            + '<p class="sub" style="margin:6px 0 0;font-size:.8rem">Raga identification with the Sa unknown, on synthetic test clips. Precision, recall and F1 are averaged over the 30 ragas. Test B is a harder, shifted set. Chance level is 3%.</p>')
