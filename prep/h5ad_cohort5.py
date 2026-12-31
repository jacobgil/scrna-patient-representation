"""python3 -P prep/h5ad_cohort5.py prep/configs/<name>.json [--dry]
Config-driven converter for h5ad deposits (fifth search pass, docs/cohorts5.md). Same output as prep/h5ad_cohort.py, plus what the
2026-12-26 review asked for: every inclusion decision is made per SAMPLE (a filter column that varies inside a sample is an error),
one sample per patient by a rule that never reads the label, duplicate gene symbols summed, all values checked to be integers,
required meta.json fields, extra per-sample columns (batch, site, chemistry) written to samples.csv and tabulated against the label,
and counts.npz written last. --dry prints the sample table and the tabulations without reading the matrix.
Config keys:
  name, file; counts: "auto" (raw/X if present, else X), "X", "raw" or "layers/<key>"; gene_col: var column (default feature_name, else index)
  sample, patient: obs columns (sample defaults to patient); celltype, celltype_major: obs columns (optional)
  filter: {obs column: [allowed values]}   sample-level; label: {"col":, "pos": [...], "neg": [...]}  samples with other values are dropped
  pick: [[obs column, [values in order of preference]], ...]  one sample per patient: first by these columns in order, then most cells
  sample_cols: {name in samples.csv: obs column}; cap (2000), min_cells (50); drop_gene_suffix: features whose name ends so are removed (antibody tags)
  citation, source, label_text, timing, treatment, tissue, assay, note  -> meta.json (all required except label_text)"""
import sys, os, json, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort
C = json.load(open(sys.argv[1])); DRY = '--dry' in sys.argv; f = h5py.File(C['file'], 'r'); o = f['obs']; CAP = C.get('cap', 2000); MIN = C.get('min_cells', 50)
for k in ('citation', 'source', 'timing', 'treatment', 'tissue', 'assay', 'note'): assert DRY or C.get(k), f'config lacks {k}'
dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)
def col(k):
    g = o[k]
    if isinstance(g, h5py.Group):                                                 # categorical (codes -1 = missing) or nullable array
        if 'categories' in g: c = np.append(dec(g['categories'][:]).astype(str).astype(object), 'NA'); return c[g['codes'][:]]
        g = g['values']
    if '__categories' in o and k in o['__categories']: c = np.append(dec(o['__categories'][k][:]).astype(str).astype(object), 'NA'); return c[g[:]]     # anndata < 0.7 layout
    v = g[:]; return dec(v).astype(str).astype(object) if v.dtype.kind in 'SO' else pd.Series(v).astype(str).to_numpy(dtype=object)
L = C['label']; pos, neg = [str(x) for x in L['pos']], [str(x) for x in L['neg']]; scols = C.get('sample_cols', {})
cols = {'patient': C['patient'], 'sample': C.get('sample', C['patient']), 'lab': L['col']}
for k in ('celltype', 'celltype_major'):
    if C.get(k): cols[k] = C[k]
D = pd.DataFrame({k: col(v) for k, v in cols.items()})
for k, v in scols.items(): D['s_' + k] = col(v)
for k in C.get('filter', {}): D['f_' + k] = col(k)
for k, _ in C.get('pick', []): D['p_' + k] = col(k)
per = [c for c in D.columns if c in ('patient', 'lab') or c[:2] in ('s_', 'f_', 'p_')]
nu = D.groupby('sample', observed=True)[per].nunique(); bad = nu.columns[(nu > 1).any()]
assert len(bad) == 0, f'columns that vary inside a sample (inclusion must be per sample): {list(bad)}'
S = D.groupby('sample', observed=True)[per].first(); S['cells_total'] = D.groupby('sample', observed=True).size(); S = S.reset_index(); n0 = len(S)
for k, vals in C.get('filter', {}).items(): S = S[S['f_' + k].isin([str(x) for x in vals])]
print(f'samples {n0}, after filter {len(S)}; label values of the remaining samples: {S.lab.value_counts().to_dict()}')
S = S[S.lab.isin(pos + neg)]; S = S[S.cells_total >= MIN]; print(f'with a label and >= {MIN} cells: {len(S)} samples, {S.patient.nunique()} patients')
assert (S.groupby('patient').lab.nunique() == 1).all(), 'a patient has samples with different label values'
S['_n'] = -S.cells_total; keys = []
for k, order in C.get('pick', []):
    order = [str(x) for x in order]; S['_' + k] = S['p_' + k].map({v: i for i, v in enumerate(order)}).fillna(len(order)); keys.append('_' + k)
S = S.sort_values(keys + ['_n', 'sample']).drop_duplicates('patient').sort_values('sample')                      # the rule never reads the label
S['label'] = S.lab.isin(pos).astype(int); S['detail'] = S.lab
S = S.rename(columns={'s_' + k: k for k in scols})[['sample', 'patient', 'label', 'detail'] + list(scols) + ['cells_total']]
print(S.to_string()); print('\nclass counts', S.label.value_counts().to_dict())
for k in scols:
    if S[k].nunique() <= 25: print(f'\n{k} x label\n', pd.crosstab(S[k], S.label).to_string())
print('\ncells_total by label\n', S.groupby('label').cells_total.describe().round(0).to_string())
if DRY: sys.exit()
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in sorted(D.groupby('sample', observed=True).indices.items()):
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
w = C.get('counts', 'auto'); w = ('raw' if 'raw' in f and 'X' in f['raw'] else 'X') if w == 'auto' else w
g = f['raw/X'] if w == 'raw' else f[w]; v = f['raw/var'] if w == 'raw' else f['var']; assert isinstance(g, h5py.Group) and g.attrs.get('encoding-type', 'csr_matrix') == 'csr_matrix', 'counts are not a CSR matrix'
gc = C.get('gene_col') or ('feature_name' if 'feature_name' in v else v.attrs.get('_index', '_index')); nm = v[gc]
genes = (dec(nm['categories'][:])[nm['codes'][:]] if isinstance(nm, h5py.Group) else dec(nm[:])).astype(str); shp = g.attrs['shape'] if 'shape' in g.attrs else g.attrs['h5sparse_shape']; assert shp[0] == len(D) and shp[1] == len(genes)
ip = g['indptr'][:].astype(np.int64); rows = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]; a = 0
while a < len(rows):                                                              # runs spanning at most 40,000 file rows, so memory stays bounded
    e = a + int(np.searchsorted(rows[a:a + 20000], rows[a] + 40000)); rr = rows[a:e]; a = e; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr: dat.append(d[ip[x] - lo:ip[x + 1] - lo].copy()); ind.append(i[ip[x] - lo:ip[x + 1] - lo].astype(np.int32)); ptr.append(ptr[-1] + ip[x + 1] - ip[x])
X = sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(ptr)), shape=(len(rows), len(genes)))
assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() >= 0, 'not raw integer counts'; X.eliminate_zeros()
sfx = C.get('drop_gene_suffix'); nfeat = 0
if sfx: kg = np.array([not x.endswith(sfx) for x in genes]); nfeat = int((~kg).sum()); X = X[:, np.flatnonzero(kg)]; genes = genes[kg]     # non-RNA features (antibody tags)
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = u
K = D.loc[keep]; S['cells'] = S['sample'].map(K['sample'].value_counts()).to_numpy()
meta = dict(citation=C['citation'], source=C['source'], label=f"{L['col']}: {pos} = 1, {neg} = 0; samples with any other value dropped. " + C.get('label_text', ''),
            timing=C['timing'], treatment=C['treatment'], tissue=C['tissue'], assay=C['assay'],
            note=C['note'] + f' Counts from {w} of the h5ad; ' + (f'{nfeat} features ending in {sfx} (not RNA) removed; ' if sfx else '') + f'{ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
            converter=f'prep/h5ad_cohort5.py {sys.argv[1]}')
c = Cohort(C['name'], X, genes, K[[k for k in ('sample', 'celltype', 'celltype_major') if k in K]], S, meta)
d = f'data/{c.name}'; os.makedirs(d, exist_ok=True); open(f'{d}/genes.txt', 'w').write('\n'.join(c.genes) + '\n')
c.cells.to_csv(f'{d}/cells.csv', index=False); c.samples.to_csv(f'{d}/samples.csv', index=False); json.dump(c.meta, open(f'{d}/meta.json', 'w'), indent=1)
sp.save_npz(f'{d}/counts.tmp.npz', c.X); os.replace(f'{d}/counts.tmp.npz', f'{d}/counts.npz')                  # counts.npz last: the night loop starts on it
print('saved', c.name, c.X.shape, 'samples', len(c.samples), 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
