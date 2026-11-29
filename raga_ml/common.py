"""Shared definitions: raga table (read from the web app so both stay identical), feature extractor, rule-based baseline."""
import json, re, math
import numpy as np

import os
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'swara-ganith-cinematic.html')
NOTES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]

def load_sc():
    s = open(HTML, encoding='utf-8').read()
    m = re.search(r'const SC=\[(.*?)\]\.map\(', s, re.S)
    return [dict(n=r[0], s=r[1], v=r[2], g=r[3], a=r[4]) for r in json.loads('[' + m.group(1) + ']')]

SC = load_sc()
# Classes = distinct note sets (ragas that share notes cannot be separated by pitch content, so they share a class)
_seen, CLASS_SC, SC2CLASS = {}, [], []
for i, r in enumerate(SC):
    k = tuple(r['s'])
    if k not in _seen:
        _seen[k] = len(CLASS_SC); CLASS_SC.append(i)
    SC2CLASS.append(_seen[k])
NCLS = len(CLASS_SC)
CLASS_NAMES = [SC[i]['n'] for i in CLASS_SC]

# ---- likelihood model of the rule-based system (identical to rank() in the web app) ----
LP = np.zeros((len(SC), 12))
for i, r in enumerate(SC):
    w = np.zeros(12); w[r['s']] = 1; w[0] = 1.5
    if 7 in r['s'] and r['v'] != 7: w[7] = 1.5
    k = len(r['s']); W = w.sum()
    LP[i] = np.log(np.where(w > 0, .9 * w / W, .1 / (12 - k)))

def rot(a, t):
    a = np.asarray(a); return np.roll(a, -t)           # a[(t+i)%12]

def fit_all(hist, t):
    """log-likelihood per observation of every table entry if Sa = t"""
    h = np.asarray(hist, float); tot = h.sum() or 1.0
    return LP @ (rot(h, t) / tot)

def class_fit(hist, t):
    L = fit_all(hist, t); out = np.full(NCLS, -1e9)
    for i, c in enumerate(SC2CLASS):
        if i == CLASS_SC[c]: out[c] = L[i]
    return out

SAW = dict(drone=40, low=6, end=4, eng=0, temp=.25, g0=.55, g1=.3, fl=.4, margin=1)

def rule_choose_sa(F, W=SAW):
    """port of chooseSa() from the web app -> (scores, probabilities)"""
    nz = lambda a: np.asarray(a, float) / (np.sum(a) or 1.0)
    lo, en, pr = nz(F['low']), nz(F['end']), np.asarray(F['pres'])
    dr = np.array([pr[t] + .5 * pr[(t + 7) % 12] for t in range(12)])
    gate = W['fl'] + (1 - W['fl']) * np.clip((pr.max() - W['g0']) / W['g1'], 0, 1)
    fit = np.array([30 * fit_all(F['hist'], t).max() for t in range(12)])
    bonus = W['drone'] * gate * (dr - dr.mean()) + W['low'] * lo + W['end'] * en
    s = fit + np.where(fit >= fit.max() - W['margin'], bonus, np.minimum(0, bonus))
    p = np.exp((s - s.max()) * W['temp']); return s, p / p.sum()

def rule_fit_only_sa(F):
    return np.array([30 * fit_all(F['hist'], t).max() for t in range(12)])

# ---- feature extractor: numpy port of chromaOf() in the web app ----
def chroma_features(x, sr, hth=2.0):
    N = 16384; hop = int(math.floor(sr * .5 + .5)); total = min(len(x), int(round(sr * 360)))
    frames = (total - N) // hop + 1
    if frames < 10: return None
    win = .5 - .5 * np.cos(2 * np.pi * np.arange(N) / (N - 1))
    kLo, kHi = math.ceil(100 * N / sr), math.floor(1800 * N / sr)
    ks = np.arange(kLo, kHi + 1)
    fine, fLow, fEnd = np.zeros(36), np.zeros(36), np.zeros(36)
    fp = np.zeros((frames, 36), np.uint8); sig = 0
    kk = {h: np.floor(ks / h + .5).astype(int) for h in range(2, 6)}
    for f in range(frames):
        seg = x[f * hop:f * hop + N] * win
        mag = np.abs(np.fft.rfft(seg))
        m0 = mag[ks]; mx = m0.max()
        if mx < 5: continue
        sig += 1
        cand = (m0 >= mx * .04) & (m0 >= mag[ks - 1]) & (m0 >= mag[ks + 1])
        if not cand.any(): continue
        kc = ks[cand]; mc = m0[cand]
        lr = np.zeros(len(kc))
        for h in range(2, 6):
            k2 = np.floor(kc / h + .5).astype(int)
            lr = np.maximum(lr, np.maximum(np.maximum(mag[k2 - 1], mag[k2]), mag[k2 + 1]) / mc)
        keep = lr <= hth
        kc, mc, lr = kc[keep], mc[keep], lr[keep]
        if len(kc) == 0: continue
        d = mag[kc - 1] - 2 * mc + mag[kc + 1]
        p = np.where(d != 0, .5 * (mag[kc - 1] - mag[kc + 1]) / np.where(d != 0, d, 1), 0)
        fr = (kc + p) * sr / N
        j = (np.floor((69 + 12 * np.log2(fr / 440)) * 3 + .5).astype(int) % 36)
        fp[f, j[lr <= .5]] = 1
        big = mc >= mx * .12
        w = mc[big] / mx; jb = j[big]; frb = fr[big]
        np.add.at(fine, jb, w)
        np.add.at(fLow, jb[frb < 260], w[frb < 260])
        if f >= frames * .88: np.add.at(fEnd, jb, w)
    ba, bs = 0, -1
    for a in (-1, 0, 1):
        sm = sum(fine[(3 * pc + a) % 36] for pc in range(12))
        if sm > bs: bs, ba = sm, a
    def fold(arr):
        return np.array([sum(arr[(3 * pc + ba + q) % 36] for q in (-1, 0, 1)) for pc in range(12)])
    pres = np.array([sum(int(any(fp[fr_, (3 * pc + ba + q) % 36] for q in (-1, 0, 1))) for fr_ in range(frames)) for pc in range(12)]) / max(1, sig)
    return dict(hist=fold(fine), low=fold(fLow), end=fold(fEnd), pres=pres, ba=ba, frames=frames)
