"""python bench.py <cohort> <method ...> [--repeats N]   Scores methods on the shared patient-level splits (spr/protocol.py), from
the block file written by build_blocks.py and the bag cache written by prep_cache.py. Low memory; safe to run in parallel lanes.
Method names
  <rep>                 blocks of a representation concatenated, standard classifier
  <rep>+f | +eq | +nnls late fusion (weighted vote | equal weights | non-negative least squares)
  <rep>+rf | +gb        random forest | gradient-boosted trees instead of logistic regression
  <rep>+tabpfn          TabPFN v2 instead of logistic regression (run with envs/tabpfn/bin/python; see spr/protocol.py)
  best_gene, best10_genes, best_state, best_ctgene, best10_ctgenes (cell type x gene; variable genes), best_any, best10_any
                        (all of those candidates pooled): single features chosen inside the training folds
  mil_* , sc_*          bag-of-cells models on the principal components; suffix @path adds per-cell pathway scores,
                        @<fm tag> runs the model on that foundation model's cell embeddings
  mil_abmil~tuned, mil_max~tuned           hyper-parameters chosen by inner patient-level CV inside each training fold
  mil_select, mil_vote, mil_stack          8 pooling architectures at default settings: chosen by inner CV in each training fold | weighted
                        vote | non-negative least-squares stack (spr/mil_select.py; asking for one computes and records all three)
  mil_ens3              rank average of the saved out-of-fold scores of mil_max, mil_mean and mil_abmil
  <fm tag>~cellmlp, pca~cellmlp            cell-level classifier trained per fold on the embeddings; patient score = mean over cells
  precise, scslide_pls  published supervised baselines on the per-cell variable genes of hvg_cells.py (spr/samplerep2.py): boosted
                        trees on cells with in-fold gene selection | scSLIDE with its PLS step fitted on the training cells
  cna, scslide, scitd   label-free published representations, blocks written by samplerep2_extra.py
  ours_v4               ours_v3 plus mil_max and mil_abmil as two more members of the vote (spr/hybrid_net.py)
  fissure+f, meniscus_fissure+f, fissure_v4, meniscus_fissure_v4
                        FISSURE multiscale clustering and Meniscus count-physics blocks (spr/fissure_meniscus.py; fissure_meniscus_extra.py)
  pca_tail, ours_v3t    5th/95th percentile of each principal component over the sample's cells (tail_extra.py), alone | as one more block of ours_v3
  ctgene_de, ctpath, ctpath+f, finestate_gene_de, finestate_gene+f, ctgene_pair
                        cell type x gene families with in-fold selection (spr/ctgene.py; tables written by ctgene_extra.py)
Results: results/v2.csv and results/oof/<cohort>/<method>.npy."""
import sys, os, time, numpy as np
from spr import protocol as PR
FM = ('geneformer_v1', 'geneformer_v2', 'geneformer_v2big', 'geneformer_v2cancer', 'scgpt', 'uce4', 'scvi_census')
SIMPLE = ('pca_mean', 'pseudobulk', 'composition', 'ct_pca_concat', 'ct_pseudobulk')
class Blocks:
    """The cohort's block file plus any runs/blocks/<cohort>.extra_*.npz written later (learned embeddings and the like)."""
    def __init__(s, files): s.z = [np.load(f) for f in files]; s.files = [k for z in s.z for k in z.files]
    def __getitem__(s, k):
        for z in s.z:
            if k in z.files: return z[k]
        raise KeyError(k)
def reps(D):
    """Representation name -> list of (block name, array)."""
    by = {}
    for k in D.files:
        if '.' in k and not k.startswith(('genes.', 'states.')): by.setdefault(k.split('.')[0], []).append((k, D[k]))
    R = dict(by); comp = by['composition']; R['ct_pseudobulk_comp'] = by['ct_pseudobulk'] + comp; R['ctpca_fc'] = by['ctpca_f'] + comp; R['simple_all'] = sum((by[s] for s in SIMPLE), [])
    for t in [k[:-4] for k in by if k.endswith('_ctf')]: R[t + '_ctfc'] = by[t + '_ctf'] + comp
    fm = [b for t in FM for s in ('_mean', '_ct') if t + s in by for b in by[t + s]]
    if fm: R['fm_all'] = fm; R['baselines_all'] = R['simple_all'] + fm; R['ours_v1_fm'] = by['ours_v1'] + fm
    R['ours_v1_simple'] = by['ours_v1'] + R['simple_all']; R['ours_v1g'] = by['ours_v1'] + by['pseudobulk']; R['ours_v12'] = by['ours_v1'] + [b for b in by['ours_v2'] if b[0].split('.')[1].startswith(('tree', 'sliced', 'spread', 'genes'))]
    fam = lambda k: k.split('.')[1].rstrip('0123456789'); res = lambda k: k.split('.')[1][len(fam(k)):]                              # ablations of ours_v1: block families and resolutions
    for f in ('comp', 'state', 'path', 'global'): R[f'abl_only_{f}'] = [x for x in by['ours_v1'] if fam(x[0]) == f]; R[f'abl_no_{f}'] = [x for x in by['ours_v1'] if fam(x[0]) != f]
    for k in ('4', '8', '16', '32'): R[f'abl_k{k}'] = [x for x in by['ours_v1'] if res(x[0]) in (k, '')]
    return R
def main():
    a = sys.argv[1:]; rp = int(a[a.index('--repeats') + 1]) if '--repeats' in a else None; a = [x for i, x in enumerate(a) if x != '--repeats' and (i == 0 or a[i - 1] != '--repeats')]; name, want = a[0], a[1:]
    import glob; D = Blocks([f'runs/blocks/{name}.npz'] + sorted(glob.glob(f'runs/blocks/{name}.extra_*.npz'))); y, g = D['y'].astype(int), D['groups']; F = PR.get_splits(name, y, g); R = None; bag = None
    def bags():
        nonlocal bag
        if bag is None: d = np.load(f'runs/prep/{name}.npz'); assert (d['y'] == y).all(); bag = (d['Z'], d['sidx'], d['types'])
        return bag
    for m in want:
        if PR.done(name, m): print(f'{m:34s} already done', flush=True); continue
        t = time.time(); n = rp or 20
        try:
            if m in ('ctgene_de', 'ctpath', 'ctpath+f', 'finestate_gene_de', 'finestate_gene+f', 'ctgene_pair'):   # cell type x gene families on the tables of ctgene_extra.py (rules in spr/ctgene.py; pre-specified, run once)
                from spr import ctgene as CG; CG.run(name, m, y, g, rp); continue
            if m in ('fissure_v4', 'meniscus_fissure_v4'):
                from spr import fissure_meniscus as FM_; FM_.run_v4(name, m, y, g, rp or 10); continue
            if m == 'ours_v3t':                             # ours_v3 plus the tail block of tail_extra.py as one more dense member (pre-specified, run once)
                R = R or reps(D); sp_ = [D['genes.all'], D['ct_pseudobulk.ct_pb'], D['states.all']]
                PR.evaluate(name, m, PR.fp_hybrid(R['ours_v1'] + R['pca_tail'], sp_, y, g), y, g, n); continue
            if m == 'ours_v4':                                   # ours_v3 plus two bag-network members (mil_max, mil_abmil) in the same vote (spr/hybrid_net.py; pre-specified, run once)
                from spr.hybrid_net import fp_hybrid_net, show
                R = R or reps(D); sp_ = [D['genes.all'], D['ct_pseudobulk.ct_pb'], D['states.all']]; Z, sidx, _ = bags(); fp = fp_hybrid_net(R['ours_v1'], sp_, Z, sidx, y, g)
                PR.evaluate(name, m, fp, y, g, rp or 10); show(fp.log); continue
            if m in ('ours_v3', 'v3_sparse_only', 'v3_ctpca'):       # dense blocks + in-fold selected sparse features, one vote
                R = R or reps(D); sp_ = [D['genes.all'], D['ct_pseudobulk.ct_pb'], D['states.all']]
                PR.evaluate(name, m, PR.fp_hybrid(R['ours_v1'] if m == 'ours_v3' else R['ctpca_fc'] if m == 'v3_ctpca' else [], sp_, y, g), y, g, n); continue
            if m.startswith('best'):                             # single features chosen inside the training folds
                kf = 10 if m.startswith('best10') else 1; src = m.split('_', 1)[1]
                X = {'gene': lambda: D['genes.all'], 'genes': lambda: D['genes.all'], 'state': lambda: D['states.all'], 'ctgene': lambda: D['ct_pseudobulk.ct_pb'], 'ctgenes': lambda: D['ct_pseudobulk.ct_pb'],
                     'any': lambda: np.hstack([D['genes.all'], D['ct_pseudobulk.ct_pb'], D['states.all'], D['composition.comp']])}[src]()
                PR.evaluate(name, m, PR.fp_select(X, y, kf), y, g, n); continue
            if m in ('precise', 'scslide_pls'):                  # supervised steps fitted on the training samples' cells inside each fold
                from spr import samplerep2 as S2
                Z, sidx, _ = bags(); e = np.load(f'runs/emb/{name}_hvg.npz'); idx = e['idx']
                if m == 'precise': PR.record(name, m, S2.precise_oof(e['E'], sidx[idx], y, F[:rp or 5]), y, t)
                else: PR.evaluate(name, m, S2.fp_scslide_pls(e['E'], Z[idx], sidx[idx], y, g), y, g, rp or 10)
                continue
            if '~cellmlp' in m:
                from spr.cellprobe import cellmlp_oof
                tag = m.split('~')[0]; Z, sidx, _ = bags()
                if tag == 'pca': E, s = Z, sidx
                else: e = np.load(f'runs/emb/{name}_{tag}.npz'); E, s = e['E'].astype(np.float32), sidx[e['idx']]
                PR.record(name, m, cellmlp_oof(E, s, y, F[:rp or 10]), y, t); continue
            if m.startswith(('mil_', 'sc_')):
                kind, _, src = m.partition('@'); kind, _, tune = kind.partition('~'); Z, sidx, lab = bags()
                if src == 'path': Z = np.hstack([Z, np.load(f'runs/prep/{name}_path.npy').astype(np.float32)])
                elif src: e = np.load(f'runs/emb/{name}_{src}.npz'); keep = e['idx']; Z, sidx, lab = e['E'].astype(np.float32), sidx[keep], lab[keep]
                if tune:
                    from spr.mil_tuned import tuned_oof; PR.record(name, m, tuned_oof(Z, sidx, y, g, kind, F[:rp or 5]), y, t); continue
                if kind in ('mil_select', 'mil_vote', 'mil_stack'):   # in-fold choice among 8 pooling architectures | weighted vote | stacked ensemble: one computation, three rows (spr/mil_select.py)
                    from spr.mil_select import select_oof, ROWS; sfx = m[len(kind):]; P, _, _ = select_oof(Z, sidx, y, g, F[:rp or 5], ckpt=f'runs/select/{name}{sfx}.npz')
                    for k in ROWS: PR.record(name, k + sfx, P[k], y, t)
                    continue
                if kind == 'mil_ens3':                           # rank average, within each test fold, of the saved out-of-fold scores of max, mean and attention pooling
                    from scipy.stats import rankdata; O = [PR.oof(name, k + ('@' + src if src else '')) for k in ('mil_max', 'mil_mean', 'mil_abmil')]; nr = min(len(o) for o in O); P = np.zeros((nr, len(y)), np.float32)
                    for r in range(nr):
                        for k in np.unique(F[r]): te = F[r] == k; P[r, te] = np.mean([rankdata(o[r, te]) / te.sum() for o in O], 0)
                    PR.record(name, m, P, y, t); continue
                from spr.mil4 import cv_auc_mil4, KINDS as K4
                if kind in K4: _, P = cv_auc_mil4(Z, sidx, lab, y, g, kind, splits=F[:rp or (5 if kind.startswith(('sc_protocell', 'sc_cellcnn')) else 10)])
                elif kind.startswith('sc_'):
                    from spr.mil3 import cv_auc_mil3; _, P = cv_auc_mil3(Z, sidx, lab, y, g, kind, splits=F[:rp or (5 if kind == 'sc_scrat' else 10)])
                else:
                    from spr.mil import cv_auc_mil, KINDS; from spr.mil2 import cv_auc_mil2
                    _, P = (cv_auc_mil if kind in KINDS else cv_auc_mil2)(Z, sidx, y, g, kind, F=F[:rp or 10])
                PR.record(name, m, P, y, t); continue
            R = R or reps(D); base, _, how = m.partition('+'); B = R[base]
            fp = PR.fp_blocks(B, y, g) if not how else PR.fp_blocks(B, y, g, fusion=True) if how == 'f' else PR.fp_blocks(B, y, g, fusion=True, how='nnls') if how == 'nnls' else PR.fp_equal(B, y, g) if how == 'eq' else PR.fp_model(B, y, how)
            PR.evaluate(name, m, fp, y, g, n if how not in ('rf', 'gb', 'tabpfn') else (rp or 10))
        except (KeyError, FileNotFoundError) as e: print(f'{m:34s} skipped: {type(e).__name__} {e}', flush=True)
if __name__ == '__main__': main()
