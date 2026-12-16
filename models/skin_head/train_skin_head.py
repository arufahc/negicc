# Trains the skin head of neg_process --skin: per DINOv3 cell, the share of the cell that is skin, from the frozen
# backbone's layer 9 + 12 tokens [768]. The model is the neutral head's: Linear(768, 256), exact GELU, Linear(256, 1),
# sigmoid. Trained in plain numpy (Adam, cross-entropy on the soft share), so the script needs no deep-learning
# package. Writes skin_head.bin (magic "SKH1", then the neutral head's layout) and metadata.json for each seed.
#
#   python train_skin_head.py --sets <dir with set_*.npz from build_set.py> --out <dir> [--seeds 0 1 2]
#
# The sets hold, per cell: tok (float16 [768]), y (the teacher's share of skin), ign (share of the cell the teacher
# did not label), img (photo number), aug (1 for the recoloured and re-exposed copy).
import argparse, glob, json, os, struct, time
import numpy as np
from scipy.special import erf

ap = argparse.ArgumentParser()
ap.add_argument('--sets', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--hidden', type=int, default=256)
ap.add_argument('--epochs', type=int, default=14)
ap.add_argument('--per_class', type=int, default=260000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

D = [np.load(f) for f in sorted(glob.glob(os.path.join(a.sets, 'set_*.npz')))]
tok = np.concatenate([d['tok'] for d in D])
y = np.concatenate([d['y'] for d in D]).astype(np.float32)
ign = np.concatenate([d['ign'] for d in D])
img = np.concatenate([d['img'] for d in D])
aug = np.concatenate([d['aug'] for d in D])
del D
print('cells', len(y), 'photos', len(np.unique(img)), flush=True)

# The split is by photo and is the same for every seed: a fifth of the photos held out for the figures, a tenth of
# the rest for choosing the epoch. A photo's recoloured copy stays on its photo's side.
ids = np.unique(img)
rng = np.random.default_rng(0)
rng.shuffle(ids)
n_te = len(ids) // 5
te = np.isin(img, ids[:n_te])
va = np.isin(img, ids[n_te:n_te + (len(ids) - n_te) // 10])
ok = ign < 0.05
tr = np.where(ok & ~te & ~va)[0]
pos = tr[y[tr] > 0.02]
pos = rng.choice(pos, min(len(pos), a.per_class), replace=False)
neg = tr[y[tr] <= 0.02]
neg = rng.choice(neg, min(len(neg), len(pos)), replace=False)
sel = np.sort(np.concatenate([pos, neg]))
X = tok[sel].astype(np.float32)
mean = X.mean(0, dtype=np.float64).astype(np.float32)
std = np.maximum(X.std(0, dtype=np.float64), 1e-6).astype(np.float32)
X = (X - mean) / std
Y = y[sel]
vi = np.where(ok & va)[0]
vi = vi[np.random.default_rng(1).choice(len(vi), min(len(vi), 200000), replace=False)]
Xv = (tok[vi].astype(np.float32) - mean) / std
Yv = y[vi]
print('training cells', len(sel), 'with some skin', len(pos), 'validation cells', len(vi), flush=True)

SQ2 = np.float32(np.sqrt(2.0))


def forward(P, x):
    h = x @ P['w1'].T + P['b1']
    phi = 0.5 * (1.0 + erf(h / SQ2))
    g = h * phi
    z = g @ P['w2'] + P['b2']
    return h, phi, g, z


def predict(P, ix):
    out = np.zeros(len(ix) if not isinstance(ix, slice) else len(y), np.float32)
    idx = np.arange(len(y))[ix] if isinstance(ix, slice) else ix
    for i in range(0, len(idx), 100000):
        x = (tok[idx[i:i + 100000]].astype(np.float32) - mean) / std
        out[i:i + 100000] = 1.0 / (1.0 + np.exp(-forward(P, x)[3]))
    return out


def bce(p, t):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())


def train(seed):
    r = np.random.default_rng(seed)
    d, hdn = X.shape[1], a.hidden
    P = dict(w1=(r.standard_normal((hdn, d)) * np.sqrt(1.0 / d)).astype(np.float32), b1=np.zeros(hdn, np.float32),
             w2=(r.standard_normal(hdn) * np.sqrt(1.0 / hdn)).astype(np.float32), b2=np.float32(-2.0))
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(v) for k, v in P.items()}
    lr, b1, b2, eps, wd, bs, t = 1e-3, 0.9, 0.999, 1e-8, 1e-4, 2048, 0
    best, best_loss = None, 1e9
    for ep in range(a.epochs):
        o = r.permutation(len(X))
        step_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / a.epochs))
        for i in range(0, len(o), bs):
            ix = o[i:i + bs]
            x, tgt = X[ix], Y[ix]
            h, phi, g, z = forward(P, x)
            p = 1.0 / (1.0 + np.exp(-z))
            dz = (p - tgt) / len(ix)
            dg = dz[:, None] * P['w2'][None, :]
            dh = dg * (phi + h * np.exp(-0.5 * h * h) / np.float32(np.sqrt(2 * np.pi)))
            G = dict(w1=dh.T @ x + wd * P['w1'], b1=dh.sum(0), w2=g.T @ dz + wd * P['w2'], b2=np.float32(dz.sum()))
            t += 1
            for k in P:
                m[k] = b1 * m[k] + (1 - b1) * G[k]
                v[k] = b2 * v[k] + (1 - b2) * G[k] * G[k]
                P[k] = (P[k] - step_lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)).astype(np.float32)
        pv = 1.0 / (1.0 + np.exp(-forward(P, Xv)[3]))
        loss = bce(pv, Yv)
        print(f'seed {seed} epoch {ep + 1:2d} validation cross-entropy {loss:.5f} mean abs error {np.abs(pv - Yv).mean():.4f}',
              flush=True)
        if loss < best_loss:
            best_loss, best = loss, {k: np.array(val, copy=True) for k, val in P.items()}
    return best


def figures(P):
    p = predict(P, slice(None))
    out = {}
    for name, msk in (('as_shot', ok & te & (aug == 0)), ('recoloured', ok & te & (aug == 1))):
        part = msk & (y > 0.02) & (y < 0.5)
        inter = (msk & (p >= 0.5) & (y >= 0.5)).sum()
        union = (msk & ((p >= 0.5) | (y >= 0.5))).sum()
        out[name] = dict(cells=int(msk.sum()), mae=float(np.abs(p - y)[msk].mean()),
                         mae_part_skin=float(np.abs(p - y)[part].mean()), overlap_at_half=float(inter / union),
                         weight_off_skin=float((p * (1 - y))[msk].sum() / p[msk].sum()))
    return out


def write_bin(P, path):
    hdn, d = P['w1'].shape
    with open(path, 'wb') as f:
        f.write(b'SKH1')
        f.write(struct.pack('<II', d, hdn))
        for arr in (mean, std, P['w1'], P['b1'], P['w2'], np.array([P['b2']], np.float32)):
            f.write(np.ascontiguousarray(arr, dtype='<f4').tobytes())


results = {}
for seed in a.seeds:
    t0 = time.time()
    P = train(seed)
    fig = figures(P)
    results[seed] = fig
    write_bin(P, os.path.join(a.out, f'skin_head_seed{seed}.bin'))
    print('seed', seed, json.dumps(fig), f'{time.time() - t0:.0f} s', flush=True)
json.dump(dict(model='Linear(768, 256), exact GELU, Linear(256, 1), sigmoid', loss='cross-entropy on the share of skin',
               optimizer='Adam, 1e-3 with a cosine fall, batch 2048, weight decay 1e-4',
               epochs=a.epochs, training_cells=int(len(sel)), training_cells_with_skin=int(len(pos)),
               photos=int(len(ids)), held_out_photos=int(n_te), held_out={str(k): v for k, v in results.items()}),
          open(os.path.join(a.out, 'training.json'), 'w'), indent=1)
