"""python3 -I tools/export_benchmark.py [--out benchmark]

Writes the shareable snapshot of the benchmark under benchmark/ (described file by file in benchmark/README.md):
results.csv, metrics.csv, leaderboard.csv, cohorts.csv, methods.csv, splits/, oof/, features/, clinical/ and export_info.json.
Also rewrites the headline table of the top-level README.md, between its leaderboard markers, from leaderboard.csv.

Safe to re-run at any time, also while bench.py lanes are appending results: results/v2.csv is read once, a partial last
line is dropped, and a cohort x method pair is exported only when its out-of-fold file reproduces its rows of v2.csv. Nothing
under results/, runs/, data/ or site/ is written. Cohort and method names come from the dictionaries of site/build_data.py,
and the metric functions from metrics.py; both files are parsed, not executed (each of them writes files when run).
Needs numpy, pandas, scikit-learn. Run with -I because it reads files under data/."""
import ast, glob, io, json, os, re, shutil, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'benchmark'
STANDARD = (('pseudobulk', 'pseudobulk.pb'), ('pca_mean', 'pca_mean.pca_mean'), ('composition', 'composition.comp'),
            ('ct_pca_concat', 'ct_pca_concat.ct_pca'), ('qc', 'qc.qc'))          # key in standard.npz, key in runs/blocks/<cohort>.npz
BLOCKS = 'ours_v1.'                                                             # the dense blocks of the maintainers' rows


def parsed(path, names=(), functions=()):
    """Literal assignments and plain functions of a script, taken from its syntax tree without running the script."""
    ns = {'np': np, 'pd': pd, 'roc_curve': roc_curve}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            ns[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            exec(compile(ast.Module([node], []), path, 'exec'), ns)
    missing = [n for n in tuple(names) + tuple(functions) if n not in ns]
    assert not missing, f'{path}: {missing} not found'
    return ns


def read_results(path):
    """results/v2.csv read once; a last line without a newline (a writer in mid-append) is dropped."""
    raw = open(path, 'rb').read()
    if not raw.endswith(b'\n'): raw = raw[:raw.rfind(b'\n') + 1]
    d = pd.read_csv(io.BytesIO(raw), on_bad_lines='skip')
    d['auc'] = pd.to_numeric(d['auc'], errors='coerce'); d['repeat'] = pd.to_numeric(d['repeat'], errors='coerce')
    d = d.dropna(subset=['cohort', 'method', 'repeat', 'auc']); d['repeat'] = d['repeat'].astype(int)
    return d.drop_duplicates(['cohort', 'method', 'repeat'], keep='last')


def ranking(auc, need_share=0.5):
    """The page's leaderboard (function ranking() of site/index.html, view 'All cohorts'). auc: methods x cohorts, NaN = not run.
    Eligible: run on at least max(3, ceil(share x cohorts)) cohorts. The share of other eligible methods a method beats is taken
    per cohort and averaged; average rank = 1 + (1 - share) x (eligible - 1). The adjusted mean fills a method's missing cohorts
    from its mean difference to the (upper) median of the methods that were run on every cohort."""
    A = auc.to_numpy(float); n = A.shape[1]; need = max(3, int(np.ceil(n * need_share)))
    has = ~np.isnan(A); el = np.flatnonzero(has.sum(1) >= need); full = [i for i in el if has[i].all()]
    med = np.array([np.sort(A[full, j])[len(full) >> 1] if full else 0.5 for j in range(n)]); base = med.mean(); rows = []
    for i in el:
        h = np.flatnonzero(has[i]); beats = []
        for j in h:
            o = [x for x in el if x != i and has[x, j]]
            beats.append(np.mean([A[x, j] < A[i, j] for x in o]) if o else 0.5)
        raw = A[i, h].mean(); adj = raw if len(h) == n else base + (A[i, h] - med[h]).mean()
        rows.append(dict(method=auc.index[i], cohorts=len(h), mean_auroc=raw, mean_auroc_adjusted=adj, beats=float(np.mean(beats))))
    L = pd.DataFrame(rows); L['average_rank'] = 1 + (1 - L.beats) * (len(L) - 1)
    L = L.sort_values(['beats', 'mean_auroc_adjusted'], ascending=False, kind='stable').reset_index(drop=True); L.insert(0, 'rank', np.arange(1, len(L) + 1))
    return L, need


def write_csv(df, name):
    tmp = f'{OUT}/{name}.tmp'; df.to_csv(tmp, index=False); os.replace(tmp, f'{OUT}/{name}')


def main():
    t0 = time.time()
    B = parsed('site/build_data.py', names=('C', 'TAX', 'CONF', 'MAINT', 'FM', 'MIL', 'SP', 'NAMED'), functions=('meta',))
    MT = parsed('metrics.py', functions=('bacc_at_prevalence', 'sens_at_spec', 'fast', 'per_fold'))
    C, TAX, CONF, MAINT, meta, fast, per_fold = B['C'], B['TAX'], B['CONF'], B['MAINT'], B['meta'], MT['fast'], MT['per_fold']
    fam_names = dict(re.findall(r'(\w+):\["([^"]+)"', (re.search(r'const FAM = \{(.*?)\};', open('site/index.html').read()) or [0, ''])[1]))
    d = read_results('results/v2.csv')
    cohorts = [c for c in sorted(C) if (d.cohort == c).any() and os.path.exists(f'runs/splits/{c}.npz') and os.path.exists(f'data/{c}/samples.csv')]
    for sub in ('splits', 'oof', 'features', 'clinical'): os.makedirs(f'{OUT}/{sub}', exist_ok=True)
    NOFEAT = {l.split('#')[0].strip() for l in open('tools/features_not_redistributed.txt')} - {''}   # derived tables held back until the source licence is confirmed

    # ---- splits, out-of-fold scores, raw results, metrics ----
    res, met, crow, skipped, sizes = [], [], [], [], dict(splits=0, oof=0, features=0)
    for c in cohorts:
        z = np.load(f'runs/splits/{c}.npz'); F, y, g = z['F'], z['y'].astype(int), z['groups']
        S = pd.read_csv(f'data/{c}/samples.csv', dtype={'sample': str, 'patient': str})
        assert len(S) == len(y) and (S.label.to_numpy() == y).all() and (pd.factorize(S.patient)[0] == g).all(), f'{c}: samples.csv does not match the saved splits'
        shutil.copyfile(f'runs/splits/{c}.npz', f'{OUT}/splits/{c}.npz')
        sp = pd.DataFrame(dict(sample=S['sample'], patient=S['patient'], group=g, label=y))
        sp = pd.concat([sp, pd.DataFrame(F.T, columns=[f'r{r}' for r in range(len(F))])], axis=1); write_csv(sp, f'splits/{c}.csv')
        os.makedirs(f'{OUT}/oof/{c}', exist_ok=True); keep = set()
        for m, v in d[d.cohort == c].groupby('method'):
            if m.startswith('pmics'): continue                     # unlisted exploratory rows, not part of the public export
            f = f'results/oof/{c}/{m}.npy'; v = v.sort_values('repeat')
            if not os.path.exists(f): skipped.append((c, m, 'no out-of-fold file')); continue
            P = np.load(f)
            if P.ndim != 2 or P.shape != (len(v), len(y)) or not np.isfinite(P).all() or list(v.repeat) != list(range(len(v))): skipped.append((c, m, 'out-of-fold file and result rows differ in shape')); continue
            a = np.array([roc_auc_score(y, p) for p in P])
            if np.abs(a - v.auc.to_numpy()).max() > 1e-9: skipped.append((c, m, 'out-of-fold file does not reproduce the result rows')); continue
            np.save(f'{OUT}/oof/{c}/{m}.npy', P.astype(np.float32)); keep.add(f'{m}.npy'); res.append(v[['cohort', 'method', 'repeat', 'auc']])
            pooled = np.mean([fast(y, p) for p in P], axis=0); fold = per_fold(y, P, F)
            met.append(dict(cohort=c, method=m, repeats=len(P), auroc=pooled[0], bacc=pooled[1], ap=pooled[2], sens80=pooled[3], auroc_fold=fold[0], bacc_fold=fold[1], ap_fold=fold[2], sens80_fold=fold[3], prevalence=y.mean()))
        for f in os.listdir(f'{OUT}/oof/{c}'):
            if f not in keep: os.remove(f'{OUT}/oof/{c}/{f}')
        # ---- cohort row ----
        mj = json.load(open(f'data/{c}/meta.json')); cit = re.sub(r'\s+', ' ', str(mj.get('citation', ''))); doi = re.search(r'doi:\s*(10\.\d{4,9}/[^\s,;)]+)', cit)
        p = S.groupby('patient').label.first(); cells = int(S.cells.sum()) if 'cells' in S else sum(1 for _ in open(f'data/{c}/cells.csv')) - 1
        crow.append(dict(cohort=c, name=C[c][0], disease=C[c][1], tissue=C[c][2], task=C[c][3], task_group=C[c][4], timing=C[c][5], area=TAX[c][0], therapy=TAX[c][1], sample_type=TAX[c][2],
                         patients=len(p), patients_class1=int(p.sum()), patients_class0=int((1 - p).sum()), samples=len(S), samples_class1=int(y.sum()), samples_class0=int((1 - y).sum()), cells=cells, folds=int(F.max()) + 1,
                         repeats_saved=len(F), citation=cit, doi=doi.group(1).rstrip('.') if doi else '', source=re.sub(r'\s+', ' ', str(mj.get('source', mj.get('accession', '')))), matrix=mj.get('matrix', ''),
                         label_rule=re.sub(r'\s+', ' ', str(mj.get('label', ''))), technical_confound=c in CONF, caveat=C[c][6]))
        # ---- clinical fields (prep/clinical.py), held back for the same cohorts as the feature tables ----
        cf = f'runs/clinical/{c}.csv'; co = f'{OUT}/clinical/{c}.csv'
        if os.path.exists(cf) and c not in NOFEAT:
            assert list(pd.read_csv(cf, dtype=str)['sample']) == list(S['sample']), f'{c}: clinical table does not match samples.csv'; shutil.copyfile(cf, co)
        elif os.path.exists(co): os.remove(co)
        # ---- patient-level feature tables from the block file ----
        os.makedirs(f'{OUT}/features/{c}', exist_ok=True); bf = f'runs/blocks/{c}.npz'
        if c in NOFEAT: shutil.rmtree(f'{OUT}/features/{c}'); skipped.append((c, 'features', 'listed in tools/features_not_redistributed.txt'))
        elif os.path.exists(bf):
            D = np.load(bf)
            if len(D['y']) == len(y) and (D['y'].astype(int) == y).all() and (D['groups'] == g).all():
                ids = dict(sample=S['sample'].to_numpy(str), patient=S['patient'].to_numpy(str), y=y.astype(np.int8), groups=g.astype(np.int32))
                np.savez_compressed(f'{OUT}/features/{c}/standard.npz', **ids, **{k: D[b].astype(np.float32) for k, b in STANDARD if b in D.files})
                np.savez_compressed(f'{OUT}/features/{c}/blocks.npz', **ids, **{k[len(BLOCKS):]: D[k].astype(np.float32) for k in D.files if k.startswith(BLOCKS)})
            else: skipped.append((c, 'features', 'block file does not match the saved splits'))
        else: skipped.append((c, 'features', 'no block file'))
        print(f'{c:32s} {len(keep):4d} methods  {time.time() - t0:5.0f}s', flush=True)
    for sub in ('splits', 'oof', 'features', 'clinical'):          # cohorts that left the page are removed from the export
        for f in os.listdir(f'{OUT}/{sub}'):
            if re.sub(r'\.(npz|csv)$', '', f) not in cohorts: p_ = f'{OUT}/{sub}/{f}'; shutil.rmtree(p_) if os.path.isdir(p_) else os.remove(p_)
    res = pd.concat(res, ignore_index=True); met = pd.DataFrame(met); write_csv(res, 'results.csv'); write_csv(met, 'metrics.csv'); write_csv(pd.DataFrame(crow), 'cohorts.csv')

    # ---- methods and leaderboard (the same numbers and rules as the page: per-fold AUROC, rounded to 4 decimals) ----
    A = met.pivot(index='method', columns='cohort', values='auroc_fold').reindex(columns=cohorts).round(4)
    Apool = met.pivot(index='method', columns='cohort', values='auroc').reindex(columns=cohorts)
    info = {m: meta(m) for m in A.index}; page = [m for m in A.index if info[m] is not None and A.loc[m].notna().sum() >= 2]
    M = pd.DataFrame([dict(method=m, name=info[m][0] if info[m] else '', family=info[m][1] if info[m] else 'unlisted', family_name=fam_names.get(info[m][1], info[m][1]) if info[m] else 'Not shown on the page',
                           input_space=info[m][2] if info[m] else '', description=info[m][3] if info[m] else '', on_page=m in page, from_maintainers=m in MAINT, cohorts=int(A.loc[m].notna().sum()),
                           mean_auroc_fold=A.loc[m].mean(), mean_auroc_pooled=Apool.loc[m].mean()) for m in A.index])
    write_csv(M.sort_values(['on_page', 'cohorts', 'method'], ascending=[False, False, True]), 'methods.csv')
    L, need = ranking(A.loc[page]); mi = M.set_index('method')
    for k, col in (('name', 'name'), ('family', 'family_name'), ('from_maintainers', 'from_maintainers')): L[k] = L.method.map(mi[col])
    L['cohorts_total'] = len(cohorts); L['mean_auroc_pooled'] = L.method.map(mi.mean_auroc_pooled)
    L = L[['rank', 'method', 'name', 'family', 'from_maintainers', 'cohorts', 'cohorts_total', 'mean_auroc', 'mean_auroc_adjusted', 'mean_auroc_pooled', 'beats', 'average_rank']]
    L[['mean_auroc', 'mean_auroc_adjusted', 'mean_auroc_pooled', 'beats']] = L[['mean_auroc', 'mean_auroc_adjusted', 'mean_auroc_pooled', 'beats']].round(4); L['average_rank'] = L.average_rank.round(2); write_csv(L, 'leaderboard.csv')

    # ---- headline table of the top-level README, between its two markers ----
    if os.path.exists('README.md'):
        T = ['| Rank | Method | Family | Cohorts | Mean AUROC | Average rank |', '|---|---|---|---|---|---|']
        T += [f"| {r['rank']} | {r['name']}{' (from the maintainers)' if r['from_maintainers'] else ''} (`{r['method']}`) | {r['family']} | {r['cohorts']} / {r['cohorts_total']} | {r['mean_auroc_adjusted']:.3f} | {r['average_rank']:.1f} |" for _, r in L.head(15).iterrows()]
        note = f"{len(L)} methods with results on at least {need} of {len(cohorts)} cohorts are ranked; {len(page)} methods are on the page. Snapshot of {time.strftime('%Y-%m-%d %H:%M')}."
        txt = open('README.md').read(); a, b = '<!-- leaderboard:start -->', '<!-- leaderboard:end -->'
        if a in txt and b in txt: open('README.md', 'w').write(txt[:txt.index(a) + len(a)] + '\n' + '\n'.join(T) + '\n\n' + note + '\n' + txt[txt.index(b):])

    for sub in sizes: sizes[sub] = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(f'{OUT}/{sub}') for f in fs)
    info = dict(exported=time.strftime('%Y-%m-%d %H:%M'), cohorts=len(cohorts), methods=int(res.method.nunique()), methods_on_page=len(page), cohort_method_pairs=len(met), result_rows=len(res),
                leaderboard_rows=len(L), leaderboard_min_cohorts=need, megabytes={k: round(v / 1e6, 1) for k, v in sizes.items()}, not_exported=[list(s) for s in skipped])
    json.dump(info, open(f'{OUT}/export_info.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'not_exported'})); print('not exported:', skipped or 'nothing')


if __name__ == '__main__': main()
