"""Score real labelled samples exported from the web page ('Copy this labelled sample').
Usage: python eval_real.py samples.json     (a JSON list of samples, or one sample per line)"""
import sys, json, numpy as np
import common as C
nz = lambda a: np.asarray(a, float) / (np.sum(a) or 1.0)
M = json.load(open('model_export.json'))
for T in M['sa'] + M['raga']:
    k = 0; T['li'] = []
    for v in T['l']: T['li'].append(k if v < 0 else -1); k += v < 0
def leaf(T, x):
    i = 0
    while T['l'][i] >= 0: i = T['l'][i] if x[T['f'][i]] <= T['t'][i] else T['r'][i]
    return T['lv'][T['li'][i]]
def predict(F):
    fit = np.array([30 * C.fit_all(F['hist'], t).max() for t in range(12)])
    S = np.array([np.mean([leaf(T, np.concatenate([C.rot(nz(F['hist']), t), C.rot(nz(F['low']), t), C.rot(nz(F['end']), t), C.rot(F['pres'], t), [fit[t], fit[t] - fit.max(), max(F['pres'])]])) for T in M['sa']]) for t in range(12)])
    S /= S.sum(); P = np.zeros(C.NCLS)
    for t in range(12):
        if S[t] > .02:
            cf = C.class_fit(F['hist'], t); x = np.concatenate([C.rot(nz(F['hist']), t), C.rot(F['pres'], t), C.rot(nz(F['low']), t), C.rot(nz(F['end']), t), cf - cf.max()])
            for T in M['raga']:
                lv = leaf(T, x)
                for j in range(0, len(lv), 2): P[lv[j]] += S[t] * lv[j + 1] / len(M['raga'])
    return P / P.sum(), S
txt = open(sys.argv[1]).read().strip(); data = json.loads(txt) if txt.startswith('[') else [json.loads(l) for l in txt.splitlines() if l.strip()]
name2cls = {C.SC[C.CLASS_SC[c]]['n']: c for c in range(C.NCLS)}; ok_ml = ok_sa = ok_rule = 0
for d in data:
    P, S = predict(d); true = name2cls[d['raga']]
    rs = C.rule_choose_sa(d)[0].argmax(); rule = C.class_fit(d['hist'], int(rs)).argmax()
    ok_ml += P.argmax() == true; ok_sa += S.argmax() == d['sa']; ok_rule += rule == true
    print(f"{d['raga'][:28]:28s} Sa {C.NOTES[d['sa']]:2s} | ML: {C.CLASS_NAMES[P.argmax()][:26]:26s} Sa {C.NOTES[S.argmax()]:2s} {P.max():.0%} | rule: {C.CLASS_NAMES[rule][:26]:26s} Sa {C.NOTES[int(rs)]:2s}")
n = len(data); print(f'\n{n} real samples | ML raga accuracy {ok_ml/n:.0%} | ML Sa accuracy {ok_sa/n:.0%} | rule-based raga accuracy {ok_rule/n:.0%}')
