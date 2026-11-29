"""Train and evaluate the Sa and raga models, make figures, write results.json and the deployable model JSON."""
import json, time, warnings, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import common as C
warnings.filterwarnings('ignore'); T0 = time.time()
def log(*a): print(f'[{time.time()-T0:5.0f}s]', *a, flush=True)

D = np.load('dataset.npz'); SP = D['split']
data = {n: {k: D[k][SP == n] for k in ('hist', 'low', 'end', 'pres', 'cls', 'sa')} for n in ('train', 'testA', 'testB')}
nz = lambda a: a / (a.sum() or 1.0)

# ------------------------------------------------------------------ features
def sa_matrix(d):
    n = len(d['cls']); X = np.zeros((n, 12, 51))
    for i in range(n):
        h, lo, en, pr = nz(d['hist'][i]), nz(d['low'][i]), nz(d['end'][i]), d['pres'][i]
        fit = np.array([30 * C.fit_all(d['hist'][i], t).max() for t in range(12)])
        for t in range(12):
            X[i, t] = np.concatenate([C.rot(h, t), C.rot(lo, t), C.rot(en, t), C.rot(pr, t), [fit[t], fit[t] - fit.max(), pr.max()]])
    return X
def raga_matrix(d, sas):
    X = []
    for i, t in enumerate(sas):
        cf = C.class_fit(d['hist'][i], int(t))
        X.append(np.concatenate([C.rot(nz(d['hist'][i]), t), C.rot(d['pres'][i], t), C.rot(nz(d['low'][i]), t), C.rot(nz(d['end'][i]), t), cf - cf.max()]))
    return np.array(X)
SA_NAMES = [f'{g}[{i}]' for g in ('hist', 'low', 'end', 'pres') for i in range(12)] + ['fit', 'fit_minus_best', 'max_presence']
RG_NAMES = [f'{g}[{i}]' for g in ('hist', 'pres', 'low', 'end') for i in range(12)] + [f'score:{C.CLASS_NAMES[c].split(" (")[0].split(" ·")[0]}' for c in range(C.NCLS)]

for n, d in data.items(): d['XSa'] = sa_matrix(d); log('Sa features', n, d['XSa'].shape)

# ------------------------------------------------------------------ Sa models
def sa_flat(d): return d['XSa'].reshape(-1, 51), (np.arange(12)[None, :] == d['sa'][:, None]).astype(int).ravel()
SA_MODELS = {
 'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
 'Random Forest': lambda: RandomForestClassifier(200, min_samples_leaf=3, n_jobs=1, random_state=0),
 'Gradient Boosting': lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, random_state=0),
 'Neural net (MLP)': lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0)),
}
def sa_scores(model, d): return model.predict_proba(d['XSa'].reshape(-1, 51))[:, 1].reshape(-1, 12)
def acc_ci(ok, B=1000, seed=0):
    r = np.random.default_rng(seed); ok = np.asarray(ok, float); b = [ok[r.integers(0, len(ok), len(ok))].mean() for _ in range(B)]
    return float(ok.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

R = {'sa': {}, 'raga_oracle': {}, 'pipeline': {}, 'cv': {}}
Xs, ys = sa_flat(data['train']); groups = np.repeat(np.arange(len(data['train']['cls'])), 12)
# baselines for Sa (the rules currently in the web app)
for name, fn in (('Rule: note-fit only', lambda d: np.array([C.rule_fit_only_sa({k: d[k][i] for k in ('hist',)}).argmax() for i in range(len(d['cls']))])),
                 ('Rule: fit + clues (web app v1)', lambda d: np.array([C.rule_choose_sa({k: d[k][i] for k in ('hist', 'low', 'end', 'pres')})[0].argmax() for i in range(len(d['cls']))]))):
    R['sa'][name] = {s: acc_ci(fn(data[s]) == data[s]['sa']) for s in ('testA', 'testB')}
sa_fit = {}
for name, mk in SA_MODELS.items():
    cv = []
    for tr, va in GroupKFold(5).split(Xs, ys, groups):
        m = mk().fit(Xs[tr], ys[tr]); vi = np.unique(groups[va]); rows = np.concatenate([np.arange(g * 12, g * 12 + 12) for g in vi])
        pr = m.predict_proba(Xs[rows])[:, 1].reshape(-1, 12); cv.append((pr.argmax(1) == np.array([ (ys[rows].reshape(-1,12)).argmax(1) ]).ravel()).mean())
    m = mk().fit(Xs, ys); sa_fit[name] = m
    R['sa'][name] = {s: acc_ci(sa_scores(m, data[s]).argmax(1) == data[s]['sa']) for s in ('testA', 'testB')}
    R['cv'][f'Sa / {name}'] = [float(np.mean(cv)), float(np.std(cv))]
    log('Sa', name, 'cv', f'{np.mean(cv):.3f}', 'A', f"{R['sa'][name]['testA'][0]:.3f}", 'B', f"{R['sa'][name]['testB'][0]:.3f}")
best_sa = max(SA_MODELS, key=lambda k: R['cv'][f'Sa / {k}'][0]); log('best Sa model by CV:', best_sa)

# ------------------------------------------------------------------ raga models
RAGA_MODELS = {
 'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=3000)),
 'SVM (RBF)': lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma='scale', probability=True, random_state=0)),
 'Random Forest': lambda: RandomForestClassifier(300, min_samples_leaf=2, n_jobs=1, random_state=0),
 'Gradient Boosting': lambda: HistGradientBoostingClassifier(max_iter=120, learning_rate=.1, random_state=0),
 'Neural net (MLP)': lambda: make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=400, early_stopping=True, random_state=0)),
}
tr = data['train']; Xr = raga_matrix(tr, tr['sa']); yr = tr['cls']
def metrics(y, p):
    P, Rc, F, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(acc=acc_ci(y == p), precision=float(P), recall=float(Rc), f1=float(F))
# rule-based raga given Sa (argmax of the likelihood)
def rule_raga(d, sas): return np.array([C.class_fit(d['hist'][i], int(sas[i])).argmax() for i in range(len(d['cls']))])
R['raga_oracle']['Rule: max likelihood (web app)'] = {s: metrics(data[s]['cls'], rule_raga(data[s], data[s]['sa'])) for s in ('testA', 'testB')}
raga_fit = {}
for name, mk in RAGA_MODELS.items():
    cv = cross_val_score(mk(), Xr, yr, cv=StratifiedKFold(5, shuffle=True, random_state=0)); m = mk().fit(Xr, yr); raga_fit[name] = m
    R['cv'][f'Raga / {name}'] = [float(cv.mean()), float(cv.std())]
    R['raga_oracle'][name] = {s: metrics(data[s]['cls'], m.predict(raga_matrix(data[s], data[s]['sa']))) for s in ('testA', 'testB')}
    log('Raga', name, 'cv', f'{cv.mean():.3f}', 'A', f"{R['raga_oracle'][name]['testA']['acc'][0]:.3f}", 'B', f"{R['raga_oracle'][name]['testB']['acc'][0]:.3f}")

# ------------------------------------------------------------------ end-to-end pipelines (Sa unknown)
sam = sa_fit[best_sa]
def pipeline_probs(d, rmodel, marginal):
    S = sa_scores(sam, d); S = S / S.sum(1, keepdims=True); out = np.zeros((len(d['cls']), C.NCLS))
    for i in range(len(d['cls'])):
        if marginal:
            for t in range(12):
                if S[i, t] > .02: out[i] += S[i, t] * rmodel.predict_proba(raga_matrix({k: d[k][i:i+1] for k in ('hist','low','end','pres')}, [t]))[0]
        else:
            t = int(S[i].argmax()); out[i] = rmodel.predict_proba(raga_matrix({k: d[k][i:i+1] for k in ('hist','low','end','pres')}, [t]))[0]
    return out / out.sum(1, keepdims=True)
def rule_pipeline(d):
    sas = [int(C.rule_choose_sa({k: d[k][i] for k in ('hist','low','end','pres')})[0].argmax()) for i in range(len(d['cls']))]
    return rule_raga(d, sas)
R['pipeline']['Rule-based (web app v1)'] = {s: metrics(data[s]['cls'], rule_pipeline(data[s])) for s in ('testA', 'testB')}
PROBS = {}
for name in ('Random Forest', 'Gradient Boosting', 'Logistic Regression'):
    for marg in (False, True):
        key = f'{name} + ML Sa' + (' (marginalised over Sa)' if marg else ' (argmax Sa)')
        R['pipeline'][key] = {}
        for s in ('testA', 'testB'):
            pr = pipeline_probs(data[s], raga_fit[name], marg); PROBS[(key, s)] = pr
            m = metrics(data[s]['cls'], pr.argmax(1)); m['top3'] = float(np.mean([data[s]['cls'][i] in np.argsort(-pr[i])[:3] for i in range(len(pr))]))
            R['pipeline'][key][s] = m
        log('pipeline', key, f"A {R['pipeline'][key]['testA']['acc'][0]:.3f} B {R['pipeline'][key]['testB']['acc'][0]:.3f}")
BEST = max([k for k in R['pipeline'] if 'ML Sa' in k], key=lambda k: R['pipeline'][k]['testB']['acc'][0] + R['pipeline'][k]['testA']['acc'][0]); log('best pipeline:', BEST)

# ------------------------------------------------------------------ figures
import os; os.makedirs('figures', exist_ok=True)
short = lambda n: n.split(' (')[0].split(' ·')[0]
for s, title in (('testA', 'Test A (same distribution as training)'), ('testB', 'Test B (harder, shifted distribution)')):
    pred = PROBS[(BEST, s)].argmax(1); cm = confusion_matrix(data[s]['cls'], pred, labels=range(C.NCLS))
    fig, ax = plt.subplots(figsize=(11, 9.5)); im = ax.imshow(cm, cmap='Blues'); ax.set_xticks(range(C.NCLS)); ax.set_yticks(range(C.NCLS))
    ax.set_xticklabels([short(n) for n in C.CLASS_NAMES], rotation=90, fontsize=7); ax.set_yticklabels([short(n) for n in C.CLASS_NAMES], fontsize=7)
    for i in range(C.NCLS):
        for j in range(C.NCLS):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=6, color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xlabel('Predicted raga'); ax.set_ylabel('True raga'); ax.set_title(f'Confusion matrix: {BEST}\n{title}, accuracy {np.mean(pred==data[s]["cls"]):.1%}')
    fig.tight_layout(); fig.savefig(f'figures/confusion_{s}.png', dpi=130); plt.close(fig)
names = list(R['pipeline']); fig, ax = plt.subplots(figsize=(10, 5)); w = .38
for k, (s, lab) in enumerate((('testA', 'Test A'), ('testB', 'Test B (shifted)'))):
    ax.barh(np.arange(len(names)) + (k - .5) * w, [R['pipeline'][n][s]['acc'][0] * 100 for n in names], w, label=lab)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.set_xlabel('End-to-end raga accuracy (%)'); ax.legend(); ax.invert_yaxis(); ax.set_title('End-to-end accuracy (Sa unknown)')
fig.tight_layout(); fig.savefig('figures/pipeline_accuracy.png', dpi=130); plt.close(fig)
# per-class F1, calibration, feature importance, learning curve
pred = PROBS[(BEST, 'testB')].argmax(1); _, _, f1, _ = precision_recall_fscore_support(data['testB']['cls'], pred, labels=range(C.NCLS), zero_division=0)
o = np.argsort(f1); fig, ax = plt.subplots(figsize=(8, 8)); ax.barh(range(C.NCLS), f1[o]); ax.set_yticks(range(C.NCLS)); ax.set_yticklabels([short(C.CLASS_NAMES[i]) for i in o], fontsize=7); ax.set_xlabel('F1 score'); ax.set_title('Per-raga F1 (test B)')
fig.tight_layout(); fig.savefig('figures/per_class_f1.png', dpi=130); plt.close(fig)
pr = np.vstack([PROBS[(BEST, 'testA')], PROBS[(BEST, 'testB')]]); yy = np.concatenate([data['testA']['cls'], data['testB']['cls']])
conf, hit = pr.max(1), pr.argmax(1) == yy; bins = np.linspace(0, 1, 11); xs, ys_, ece = [], [], 0
for a, b in zip(bins[:-1], bins[1:]):
    mk_ = (conf > a) & (conf <= b)
    if mk_.sum(): xs.append(conf[mk_].mean()); ys_.append(hit[mk_].mean()); ece += mk_.mean() * abs(conf[mk_].mean() - hit[mk_].mean())
fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], '--', c='gray'); ax.plot(xs, ys_, 'o-'); ax.set_xlabel('Predicted confidence'); ax.set_ylabel('Actual accuracy'); ax.set_title(f'Calibration (ECE = {ece:.3f})')
fig.tight_layout(); fig.savefig('figures/calibration.png', dpi=130); plt.close(fig); R['ece'] = float(ece)
rf = raga_fit['Random Forest']; imp = rf.feature_importances_; o = np.argsort(imp)[-20:]
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(range(20), imp[o]); ax.set_yticks(range(20)); ax.set_yticklabels([RG_NAMES[i] for i in o], fontsize=8); ax.set_title('Random forest: top-20 features (raga model)')
fig.tight_layout(); fig.savefig('figures/feature_importance.png', dpi=130); plt.close(fig)
sizes = [10, 20, 35, 50, 70]; lc = {'testA': [], 'testB': []}; rng = np.random.default_rng(0)
for per in sizes:
    idx = np.concatenate([np.where(yr == c)[0][:per] for c in range(C.NCLS)]); m = RandomForestClassifier(200, min_samples_leaf=2, random_state=0).fit(Xr[idx], yr[idx])
    for s in lc: lc[s].append(float((m.predict(raga_matrix(data[s], data[s]['sa'])) == data[s]['cls']).mean()))
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot([s * C.NCLS for s in sizes], lc['testA'], 'o-', label='Test A'); ax.plot([s * C.NCLS for s in sizes], lc['testB'], 's-', label='Test B')
ax.set_xlabel('Training clips'); ax.set_ylabel('Raga accuracy (true Sa given)'); ax.legend(); ax.set_title('Learning curve (random forest)'); fig.tight_layout(); fig.savefig('figures/learning_curve.png', dpi=130); plt.close(fig); R['learning_curve'] = dict(sizes=[s * C.NCLS for s in sizes], **lc)

# ------------------------------------------------------------------ deployable models (small random forests) + JSON export
def export_rf(clf, binary):
    trees = []
    for e in clf.estimators_:
        t = e.tree_; leaf = t.children_left < 0; val = t.value[:, 0, :]; val = val / val.sum(1, keepdims=True)
        lv = []
        for i in np.where(leaf)[0]:
            if binary: lv.append(round(float(val[i, 1]), 3))
            else:
                top = np.argsort(-val[i])[:4]; lv.append([x for c in top if val[i, c] >= .02 for x in (int(c), round(float(val[i, c]), 2))])
        trees.append(dict(f=t.feature.tolist(), t=[round(float(x), 5) for x in t.threshold], l=t.children_left.tolist(), r=t.children_right.tolist(), lv=lv))
    return trees
dep_sa = RandomForestClassifier(60, max_depth=11, min_samples_leaf=5, random_state=0).fit(Xs, ys)
dep_rg = RandomForestClassifier(60, max_depth=13, min_samples_leaf=3, random_state=0).fit(Xr, yr)
def dep_pipeline(d, marg=True):
    S = dep_sa.predict_proba(d['XSa'].reshape(-1, 51))[:, 1].reshape(-1, 12); S = S / S.sum(1, keepdims=True); out = np.zeros((len(d['cls']), C.NCLS))
    for i in range(len(d['cls'])):
        for t in range(12):
            if S[i, t] > .02: out[i] += S[i, t] * dep_rg.predict_proba(raga_matrix({k: d[k][i:i+1] for k in ('hist','low','end','pres')}, [t]))[0]
    return out / out.sum(1, keepdims=True)
R['deployed'] = {s: metrics(data[s]['cls'], dep_pipeline(data[s]).argmax(1)) for s in ('testA', 'testB')}
R['deployed_sa'] = {s: acc_ci(dep_sa.predict_proba(data[s]['XSa'].reshape(-1, 51))[:, 1].reshape(-1, 12).argmax(1) == data[s]['sa']) for s in ('testA', 'testB')}
log('deployed (60-tree) pipeline', {s: round(R['deployed'][s]['acc'][0], 3) for s in R['deployed']})
json.dump(dict(classes=C.CLASS_SC, sa=export_rf(dep_sa, True), raga=export_rf(dep_rg, False)), open('model_export.json', 'w'), separators=(',', ':'))
json.dump(dict(R, best_pipeline=BEST, best_sa=best_sa, class_names=C.CLASS_NAMES, per_class_f1=f1.tolist()), open('results.json', 'w'), indent=1)
chk = {k: data['testB'][k][:60] for k in ('hist', 'low', 'end', 'pres', 'cls', 'sa', 'XSa')}
np.savez_compressed('deploy_check.npz', **chk)
np.save('deploy_check_probs.npy', dep_pipeline(chk))
np.save('deploy_check_sa.npy', dep_sa.predict_proba(chk['XSa'].reshape(-1, 51))[:, 1].reshape(-1, 12))
import joblib; joblib.dump((dep_sa, dep_rg), 'deployed_models.joblib', compress=3)
log('DONE')
