"""Domain-randomised synthetic raga recordings (voice/instrument + optional tanpura drone + noise + reverb)."""
import numpy as np
from scipy.signal import fftconvolve

STD = dict(dur=(20, 32), noise=(.005, .08), p_drone=.7, drone_amp=(.05, .5), alpha=(.6, 2.0), vib=(0, 35),
           p_reverb=.3, p_rare=.2, rare_mult=(.1, 1.0), pa_mult=(1, 3), p_pa_string=.8, detune=45)
SHIFT = dict(dur=(14, 26), noise=(.08, .25), p_drone=.4, drone_amp=(.02, .8), alpha=(.3, 3.0), vib=(10, 70),
             p_reverb=.8, p_rare=.4, rare_mult=(.02, .5), pa_mult=(2, 6), p_pa_string=.5, detune=50)

def synth_clip(rng, degrees, vadi, sa, cfg, sr=22050):
    n = int(rng.uniform(*cfg['dur']) * sr); tt = np.arange(n) / sr
    degs = sorted(degrees)
    w = np.ones(len(degs))
    for i, d in enumerate(degs):
        if d == 0: w[i] *= rng.uniform(1, 3)
        if d == vadi: w[i] *= rng.uniform(1, 3)
        if d == 7: w[i] *= rng.uniform(*cfg['pa_mult'])
        elif d != 0 and rng.random() < cfg['p_rare']: w[i] *= rng.uniform(*cfg['rare_mult'])
    ext = [d + 12 * o for o in (0, 1) for d in degs]; ew = np.tile(w, 2) * np.repeat([1, .6], len(degs))
    ew = ew / ew.sum(); base = 48 + sa + (-12 if rng.random() < .15 else 0)
    # melody as a weighted random walk on the extended scale
    pos = int(rng.integers(len(ext))); ts, tg, amp = [], [], []; t = 0.0
    while t < n / sr:
        ts.append(t); dur = rng.uniform(.18, 1.3)
        if rng.random() < .65: pos = int(np.clip(pos + rng.choice([-2, -1, 1, 2]), 0, len(ext) - 1))
        else: pos = int(rng.choice(len(ext), p=ew))
        tg.append(base + ext[pos]); amp.append(0.0 if rng.random() < .08 else rng.uniform(.6, 1.0)); t += dur
    ts, tg, amp = np.array(ts), np.array(tg, float), np.array(amp)
    prev = np.concatenate([[tg[0]], tg[:-1]]); gl = np.minimum(.1, .4 * np.diff(np.append(ts, ts[-1] + 1)))
    bt = np.ravel(np.column_stack([ts, ts + gl])); bv = np.ravel(np.column_stack([prev, tg]))
    midi = np.interp(tt, bt, bv); idx = np.clip(np.searchsorted(ts, tt, 'right') - 1, 0, len(ts) - 1)
    vdepth = rng.uniform(*cfg['vib'], len(ts)) * (rng.random(len(ts)) < .8)
    gdepth = rng.uniform(40, 120, len(ts)) * (rng.random(len(ts)) < .12)
    vib = vdepth[idx] * np.sin(2 * np.pi * rng.uniform(4.5, 7) * tt) + gdepth[idx] * np.sin(2 * np.pi * rng.uniform(2, 4) * tt)
    det = rng.uniform(-cfg['detune'], cfg['detune'])
    f = 440 * 2 ** ((midi + (vib + det) / 100 - 69) / 12)
    ph = np.cumsum(2 * np.pi * f / sr); H = int(rng.integers(4, 12)); al = rng.uniform(*cfg['alpha'])
    mel = sum(np.sin(h * ph) / h ** al for h in range(1, H + 1))
    env = amp[idx]; cs = np.cumsum(env); k = int(.02 * sr)
    env = (cs[k:] - cs[:-k]) / k; env = np.concatenate([np.full(k, env[0]), env])[:n]
    mel = mel * env; mel /= (np.abs(mel).max() + 1e-9)
    if rng.random() < cfg['p_reverb']:
        L = int(rng.uniform(.2, .7) * sr); ir = np.random.default_rng(int(rng.integers(1e9))).standard_normal(L) * np.exp(-np.arange(L) / (L / 5))
        wet = fftconvolve(mel, ir)[:n]; wet /= (np.abs(wet).max() + 1e-9); mel = (1 - .4) * mel + .4 * wet
    sig = mel
    if rng.random() < cfg['p_drone']:
        T = rng.uniform(.8, 1.5); tau = rng.uniform(.8, 2.0); a = rng.uniform(*cfg['drone_amp']); dr = np.zeros(n)
        fifth = 7 if rng.random() < cfg['p_pa_string'] else (5 if rng.random() < .75 else 11)
        strings = [48 + sa + fifth - 12, 48 + sa, 48 + sa, 48 + sa - 12]; sustained = rng.random() < .3
        for si, m in enumerate(strings):
            fs = 440 * 2 ** ((m + det / 100 - 69) / 12)
            e = np.ones(n) if sustained else np.exp(-(((tt - si * T / 4) % T)) / tau)
            dr += e * sum(np.sin(2 * np.pi * fs * h * tt + si) / h ** .5 for h in range(1, 9))
        sig = sig + a * dr / (np.abs(dr).max() + 1e-9)
    sig = sig + rng.uniform(*cfg['noise']) * rng.standard_normal(n) * .5
    return (.8 * sig / (np.abs(sig).max() + 1e-9)).astype(np.float32), sr
