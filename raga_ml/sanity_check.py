"""Sanity test run BEFORE any model training: with correct labels, the old rule-based method must beat chance by a lot."""
import numpy as np, common as C, synth as S
rng = np.random.default_rng(7); ok_sa = ok_r = n = 0
for c in range(C.NCLS):
    for _ in range(4):
        r = C.SC[C.CLASS_SC[c]]; sa = int(rng.integers(12)); x, sr = S.synth_clip(rng, r['s'], r['v'], sa, S.STD)
        F = C.chroma_features(x.astype(np.float64), sr); n += 1
        ok_sa += int(C.rule_fit_only_sa(F).argmax() == sa); ok_r += int(C.class_fit(F['hist'], sa).argmax() == c)
print(f'{n} clips | Sa by note fit alone: {ok_sa/n:.0%} | raga by max likelihood with TRUE Sa: {ok_r/n:.0%} | chance = {1/C.NCLS:.0%}')
assert ok_r / n > .4, 'labels or features are inconsistent'
