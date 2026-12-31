"""Patient-level representations using FISSURE (fissure-cluster) and Meniscus (meniscus-sc).

Label-free representations computed once per cohort on all cells (matching build_blocks.py):
  fissure            Multiscale diffusion-flow clustering (fissure-cluster) on the cohort's 30 principal components:
                     centred log-ratio composition, shrunk per-cluster state shift, and within-cluster spread at the
                     calibrated natural partition and hierarchical cuts k in (4, 8, 16, 32).
  meniscus_fissure   Count-physics preprocessing (meniscus-sc: ambient RNA decontamination, doublet weighting, and
                     Anscombe-NB latent space) paired with FISSURE multiscale clustering on both the Meniscus latent
                     space and the cohort's 30 principal components, plus singlet-weighted cleaned pseudobulk.
                     Raw-count cohorts only (cohorts declaring normalized/logged matrices are skipped).

Hybrid + cell/bag-network rows (evaluated strictly per fold on the saved splits):
  fissure_v4           fissure multiscale blocks + whole-sample pseudobulk + sparse feature selection (fp_hybrid),
                       rank-blended per test fold with attention-MIL and max-MIL on the 30 principal components.
  meniscus_fissure_v4  meniscus_fissure hybrid blocks rank-blended per test fold with a cell-level MLP on the
                       Meniscus latent space and attention/max MIL on the 30 principal components.
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

from .core import Prep, clr, shrunk_shift
from . import methods as M, protocol as PR


def _by_group(sidx, ns, lab, Mx):
    lab = np.asarray(lab, np.int64)
    K = int(lab.max()) + 1
    idx = sidx * K + lab
    A = sp.csr_matrix((np.ones(len(idx), np.float32), (idx, np.arange(len(idx)))), shape=(ns * K, len(idx)))
    cnt = np.asarray(A.sum(1)).ravel().reshape(ns, K)
    Sm = A @ Mx
    Sm = Sm.toarray() if sp.issparse(Sm) else np.asarray(Sm)
    return cnt, (Sm / np.maximum(cnt.reshape(-1, 1), 1)).reshape(ns, K, -1)


def _spread(sidx, ns, lab, Z, tau=20.0, n_pc=10, rows=None):
    d = min(n_pc, Z.shape[1])
    cnt, m1 = _by_group(sidx, ns, lab, Z[:, :d])
    _, m2 = _by_group(sidx, ns, lab, Z[:, :d] ** 2)
    v = np.log(np.maximum(m2 - m1 ** 2, 1e-4)) / 2.0
    return cnt, shrunk_shift(np.maximum(cnt - 1, 0), v, tau, rows=rows)


def _quantiles(sidx, ns, arr, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    arr = np.asarray(arr, np.float32).ravel()
    out = np.zeros((ns, len(qs) + 2), np.float32)
    order = np.argsort(sidx, kind="stable")
    b = np.r_[0, np.cumsum(np.bincount(sidx, minlength=ns))]
    for i in range(ns):
        ix = order[b[i]:b[i + 1]]
        if len(ix):
            v = arr[ix]
            out[i, :len(qs)] = np.quantile(v, qs)
            out[i, len(qs)] = v.mean()
            out[i, len(qs) + 1] = v.std()
    return out


def _sanitize(blocks, ns):
    out = []
    for name, X in blocks:
        X = np.asarray(X, np.float32)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[0] != ns or X.shape[1] == 0:
            continue
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if X.std(0).max() <= 1e-10:
            continue
        out.append((name, X))
    return out


def build_fissure_blocks(Z, L_hvg, sidx, ns, prefix="fis", include_genes=False, rows=None, device="auto"):
    """Fit FISSURE on Z and return multiscale patient-level blocks [(name, ns x d)]."""
    import fissure

    fis = fissure.Fissure(device=device).fit(np.asarray(Z, np.float64))
    lab_nat = np.asarray(fis.labels_, np.int64)
    k_nat = int(lab_nat.max()) + 1
    n_cand = int(fis.stats_.get("n_candidates", k_nat))
    scales = [("nat", lab_nat)]
    seen = {k_nat}
    for k in (4, 8, 16, 32):
        if 2 <= k <= n_cand and k not in seen:
            lk = np.asarray(fis.cut(k), np.int64)
            if int(lk.max()) + 1 >= 2:
                scales.append((f"k{k}", lk))
                seen.add(int(lk.max()) + 1)

    S = sp.csr_matrix((np.ones(len(sidx), np.float32), (sidx, np.arange(len(sidx)))), shape=(ns, len(sidx)))
    ncell = np.maximum(np.asarray(S.sum(1)).ravel(), 1.0)
    blocks = [(f"{prefix}_global", np.asarray(S @ Z) / ncell[:, None])]
    ct_genes, fine_states = None, None

    for tag, lab in scales:
        lab = pd.factorize(lab)[0].astype(np.int64)
        K = int(lab.max()) + 1
        if K < 2:
            continue
        cnt, m = _by_group(sidx, ns, lab, Z)
        blocks.append((f"{prefix}_comp_{tag}", clr(cnt)))
        ok = M._populated(cnt, frac=0.5)
        blocks.append((f"{prefix}_state_{tag}", shrunk_shift(cnt, m, 10.0, rows=rows)[:, ok].reshape(ns, -1)))
        if tag == "nat" or (K <= 16 and tag == scales[0][0]):
            _, sp_ = _spread(sidx, ns, lab, Z, tau=20.0, n_pc=10, rows=rows)
            blocks.append((f"{prefix}_spread_{tag}", sp_[:, ok].reshape(ns, -1)))
            if include_genes and L_hvg is not None:
                _, gm = _by_group(sidx, ns, lab, L_hvg)
                g_arr = shrunk_shift(cnt, gm, 10.0, rows=rows)[:, ok].reshape(ns, -1)
                blocks.append((f"{prefix}_genes_{tag}", g_arr))
                if ct_genes is None:
                    ct_genes = g_arr
        fine_states = clr(cnt)

    return _sanitize(blocks, ns), ct_genes, fine_states


def fissure_blocks(P, include_genes=False, device="auto"):
    """Label-free FISSURE multiscale blocks on P.Z."""
    L_hvg = P.L[:, P.hvg] if include_genes else None
    blocks, ct_genes, fine_states = build_fissure_blocks(
        P.Z, L_hvg, P.c.sidx, P.ns, prefix="fis", include_genes=include_genes, device=device
    )
    return blocks, ct_genes, fine_states


def meniscus_fissure_blocks(P, device="auto", seed=0):
    """Label-free Meniscus count-physics preprocessing + FISSURE multiscale blocks.

    Requires raw integer counts (raises ValueError on normalized/logged cohorts).
    Returns (blocks, X_meniscus, men_pb_all, m_ct_genes, m_fine_states).
    """
    import anndata as ad
    import meniscus

    if P.c.meta.get("normalized") or P.c.meta.get("logged"):
        raise ValueError(f"{P.c.name}: meniscus requires raw counts (matrix={P.c.meta.get('matrix')!r})")

    sids = P.c.cells["sample"].astype(str).to_numpy()
    genes = [str(g) for g in P.c.genes]
    adata = ad.AnnData(
        X=P.c.X.tocsr(),
        obs=pd.DataFrame({"sample": sids}),
        var=pd.DataFrame(index=pd.Index(genes)),
    )
    model = meniscus.Meniscus(device=device, seed=seed)
    adata = model.fit_transform(adata, sample_key="sample", copy=False)

    X_men = np.asarray(adata.obsm["X_meniscus"], np.float32)
    X_clean = adata.layers["meniscus_clean"].tocsr().astype(np.float32)
    dbl_p = np.asarray(adata.obs["meniscus_doublet_prob"], np.float32)
    amb_f = np.asarray(adata.obs["meniscus_ambient_fraction"], np.float32)
    w_singlet = np.clip(1.0 - dbl_p, 0.05, 1.0)

    lib = np.asarray(X_clean.sum(1)).ravel()
    lib[lib <= 0] = 1.0
    L_clean = sp.diags(1e4 / lib).dot(X_clean).tocsr()
    L_clean.data = np.log1p(L_clean.data)
    Sw = sp.csr_matrix((w_singlet, (P.c.sidx, np.arange(len(P.c.sidx)))), shape=(P.ns, len(P.c.sidx)))
    wsum = np.maximum(np.asarray(Sw.sum(1)).ravel(), 1e-6)
    men_pb_hvg = np.asarray((Sw @ L_clean[:, P.hvg]).todense(), np.float32) / wsum[:, None]
    ok_g = np.asarray((L_clean > 0).mean(0)).ravel() >= 0.01
    men_pb_all = np.asarray((Sw @ L_clean[:, ok_g]).todense(), np.float32) / wsum[:, None]

    m_blocks, m_ct_genes, m_fine_states = build_fissure_blocks(
        X_men, L_clean[:, P.hvg], P.c.sidx, P.ns, prefix="mfis", include_genes=True, device=device
    )
    p_blocks, _, _ = build_fissure_blocks(
        P.Z, P.L[:, P.hvg], P.c.sidx, P.ns, prefix="fis", include_genes=True, device=device
    )
    blocks = _sanitize(
        m_blocks + [
            ("men_pb", men_pb_hvg),
            ("men_amb_q", _quantiles(P.c.sidx, P.ns, amb_f)),
            ("men_dbl_q", _quantiles(P.c.sidx, P.ns, dbl_p)),
        ] + p_blocks,
        P.ns,
    )
    return blocks, X_men, men_pb_all, m_ct_genes, m_fine_states


def rank_blend(oofs, weights, F):
    """Per-test-fold rank average of out-of-fold score arrays (repeats x samples), using no test labels."""
    R = min(len(o) for o in oofs)
    n = oofs[0].shape[1]
    P = np.zeros((R, n), np.float32)
    w = np.asarray(weights, np.float64)
    w = w / w.sum()
    for r in range(R):
        for k in np.unique(F[r]):
            te = np.flatnonzero(F[r] == k)
            sc = np.zeros(len(te), np.float64)
            for o, wi in zip(oofs, w):
                sc += wi * (rankdata(o[r, te]) / max(len(te), 1))
            P[r, te] = sc.astype(np.float32)
    return P


def run_v4(name, kind, y, groups, repeats=10):
    """Evaluate fissure_v4 or meniscus_fissure_v4 on the saved splits and record via spr.protocol.record."""
    import time
    from .cellprobe import cellmlp_oof
    from .mil import cv_auc_mil

    t0 = time.time()
    F = PR.get_splits(name, y, groups)[:repeats]
    prep = np.load(f"runs/prep/{name}.npz")
    Z, sidx = prep["Z"], prep["sidx"]
    ex = np.load(f"runs/blocks/{name}.extra_fissure_meniscus.npz")

    if kind == "fissure_v4":
        blocks = [(k, ex[k]) for k in ex.files if k.startswith("fissure_full.")]
        G_all = ex["sparse_fis.G_all"]
        blocks = blocks + [("pb_all", G_all)]
        sparse = [ex[k] for k in ("sparse_fis.G_all", "sparse_fis.ct_genes", "sparse_fis.fine_states") if k in ex.files]
        fp = PR.fp_hybrid(blocks, sparse, y, groups, k_feat=10)
        P_hyb = np.zeros((len(F), len(y)), np.float32)
        for r in range(len(F)):
            for k in np.unique(F[r]):
                te = np.flatnonzero(F[r] == k)
                tr = np.flatnonzero(F[r] != k)
                P_hyb[r, te] = fp(tr, te, r, int(k))
        _, P_ab = cv_auc_mil(Z, sidx, y, groups, "mil_abmil", repeats=len(F), F=F)
        _, P_mx = cv_auc_mil(Z, sidx, y, groups, "mil_max", repeats=len(F), F=F)
        P_out = rank_blend([P_hyb, P_ab, P_mx], [2.0, 1.0, 1.0], F)
    elif kind == "meniscus_fissure_v4":
        blocks = [(k, ex[k]) for k in ex.files if k.startswith("meniscus_fissure.")]
        if not blocks:
            raise KeyError(f"{name}: no meniscus_fissure blocks (non-count cohort or extra script not run)")
        sparse = [ex[k] for k in ("sparse_men.pb_all", "sparse_men.ct_genes", "sparse_men.fine_states") if k in ex.files]
        fp = PR.fp_hybrid(blocks, sparse, y, groups, k_feat=10)
        P_hyb = np.zeros((len(F), len(y)), np.float32)
        for r in range(len(F)):
            for k in np.unique(F[r]):
                te = np.flatnonzero(F[r] == k)
                tr = np.flatnonzero(F[r] != k)
                P_hyb[r, te] = fp(tr, te, r, int(k))
        emb = np.load(f"runs/emb/{name}_meniscus.npz")["E"]
        P_cm = cellmlp_oof(emb, sidx, y, F)
        _, P_ab = cv_auc_mil(Z, sidx, y, groups, "mil_abmil", repeats=len(F), F=F)
        _, P_mx = cv_auc_mil(Z, sidx, y, groups, "mil_max", repeats=len(F), F=F)
        P_out = rank_blend([P_hyb, P_cm, P_ab, P_mx], [2.0, 1.0, 0.5, 0.5], F)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    return PR.record(name, kind, P_out, y, t0)
