"""python3 -P prep/clinical.py [cohort ...]   Clinical fields of every sample, and the block of the `clinical` baseline.

Reads prep/configs/clinical.json (which field of which public file), writes runs/clinical/<cohort>.csv (one row per sample, in
the order of samples.csv) and runs/blocks/<cohort>.extra_clinical.npz with the block `clinical.clinical`, which
`python3 bench.py <cohort> clinical` scores with the standard classifier. The label is only copied, never used.

Encoding: numeric fields as they are, missing values set to the cohort median; one 0/1 column per category held by at least two
samples; an unknown category is all zeros, so that "not recorded" is not a feature. A field that takes several values within a
sample's cells takes the most frequent recorded one."""
import h5py, json, os, re, sys, numpy as np, pandas as pd
MISSING = {'', 'nan', 'unknowm', 'na', 'n/a', 'none', 'unknown', 'not_known', 'not known', 'never or unknown'}
DECADE = {w: 10 * i for i, w in enumerate('first second third fourth fifth sixth seventh eighth ninth tenth'.split())}
STAGE = {'young adult': 30., 'prime adult': 35., 'middle aged': 52., 'late adult': 70.}          # CELLxGENE stages without a number: approximate centres
def number(v):
    """A number, or the midpoint of a band ('50-64', 'sixth decade stage', '60-79 year-old stage'); an open band gives its bound."""
    v = str(v); m = re.match(r'(\w+) decade', v)
    if m and m[1] in DECADE: return DECADE[m[1]] + 5.
    for k, x in STAGE.items():
        if k in v: return x
    n = [float(x) for x in re.findall(r'\d+\.?\d*', v)]; return float(np.mean(n[:2])) if n else np.nan
def column(o, k):
    g = o[k]; txt = lambda a: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a] + ['nan'])
    if isinstance(g, h5py.Group): return txt(g['categories'][:])[g['codes'][:]]
    if '__categories' in o and k in o['__categories']: return txt(o['__categories'][k][:])[g[:]]
    v = g[:]; return txt(v)[:-1] if v.dtype == object else v.astype(str)
def table(c, cfg):
    S = pd.read_csv(f'data/{c}/samples.csv', dtype=str, keep_default_na=False); want = [x for t in ('num', 'cat', 'flag') for x in cfg.get(t, {}).values()]
    if cfg['src'] == 'samples': X = S
    else:
        if cfg['src'].endswith('.h5ad'):
            with h5py.File(cfg['src'], 'r') as h: D = pd.DataFrame({k: column(h['obs'], k) for k in [cfg['key']] + want})
        else: D = pd.read_csv(cfg['src'], usecols=[cfg['key']] + want, dtype=str, keep_default_na=False)
        D = D.drop_duplicates() if cfg.get('once') else D
        most = lambda x: (lambda v: v.mode().iloc[0] if len(v) else '')(x[~x.str.strip().str.lower().isin(MISSING - {'none', 'never or unknown'})])
        D = D.groupby(cfg['key'])[want].agg(most); short = S['sample'].str.split('|').str[1] if S['sample'].str.contains('|', regex=False).all() else S['sample']
        ids = max((S['sample'], S['patient'], short), key=lambda v: v.isin(D.index).sum()); assert ids.isin(D.index).all(), f'{c}: {(~ids.isin(D.index)).sum()} samples not found in {cfg["src"]}'
        X = D.loc[ids].reset_index(drop=True)
    T = S[['sample', 'patient']].copy(); clean = lambda v: '' if str(v).strip().lower() in MISSING else str(v).strip()
    for n, k in cfg.get('num', {}).items(): T[n] = X[k].map(number)
    for n, k in cfg.get('cat', {}).items(): T[n] = X[k].map(clean)
    for n, k in cfg.get('flag', {}).items(): T[n] = X[k].map(lambda v: 'no' if str(v).strip().lower() == 'none' else ('yes' if clean(v) else ''))
    for n, k in cfg.get('samples_cat', {}).items(): T[n] = S[k].map(clean)
    return S, T
def block(T, num):
    cols, names = [], []
    for n in T.columns[2:]:
        if n in num:
            v = T[n].to_numpy(float); assert np.isfinite(v).any(), n; cols.append(np.where(np.isfinite(v), v, np.nanmedian(v))); names.append(n)
        else:
            for u in sorted(set(T[n]) - {''}):
                if (T[n] == u).sum() >= 2: cols.append((T[n] == u).to_numpy(float)); names.append(f'{n}={u}')
    return np.array(cols).T, names
if __name__ == '__main__':
    A = json.load(open('prep/configs/clinical.json')); os.makedirs('runs/clinical', exist_ok=True)
    for c in sys.argv[1:] or [k for k in A if k[0] != '_']:
        S, T = table(c, A[c]); X, names = block(T, A[c].get('num', {})); T.to_csv(f'runs/clinical/{c}.csv', index=False)
        np.savez(f'runs/blocks/{c}.extra_clinical.npz', **{'clinical.clinical': X.astype(np.float32)}); print(f'{c:30s} {len(T):4d} samples  {", ".join(names)}', flush=True)
