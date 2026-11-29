"""Generate the synthetic dataset and extract features. Usage: python build_dataset.py"""
import sys, time, numpy as np
import common as C, synth as S

SPLITS = [('train', S.STD, 70, 101), ('testA', S.STD, 20, 202), ('testB', S.SHIFT, 20, 303)]
rows = []; t0 = time.time(); total = sum(n for _, _, n, _ in SPLITS) * C.NCLS; done = 0
for name, cfg, per, seed in SPLITS:
    rng = np.random.default_rng(seed)
    for c in range(C.NCLS):
        r = C.SC[C.CLASS_SC[c]]
        for _ in range(per):
            sa = int(rng.integers(12)); x, sr = S.synth_clip(rng, r['s'], r['v'], sa, cfg)
            F = C.chroma_features(x.astype(np.float64), sr)
            if F is None: continue
            rows.append((name, c, sa, F)); done += 1
            if done % 100 == 0: print(f'{done}/{total}  {time.time()-t0:.0f}s', flush=True)
np.savez_compressed('dataset.npz',
    split=np.array([r[0] for r in rows]), cls=np.array([r[1] for r in rows]), sa=np.array([r[2] for r in rows]),
    hist=np.array([r[3]['hist'] for r in rows]), low=np.array([r[3]['low'] for r in rows]),
    end=np.array([r[3]['end'] for r in rows]), pres=np.array([r[3]['pres'] for r in rows]))
print('DONE', len(rows), 'clips', f'{time.time()-t0:.0f}s', flush=True)
