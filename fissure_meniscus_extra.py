"""python fissure_meniscus_extra.py <cohort>   Computes label-free FISSURE (fissure-cluster) and Meniscus (meniscus-sc)
sample representation blocks (spr/fissure_meniscus.py) and saves runs/blocks/<cohort>.extra_fissure_meniscus.npz
(and Meniscus cell embeddings to runs/emb/<cohort>_meniscus.npz for raw-count cohorts).
Then run:
  python3 bench.py <cohort> fissure+f fissure_v4 meniscus_fissure+f meniscus_fissure_v4
"""
import os, sys, time
import numpy as np
from spr.data import load
from spr.core import Prep
from spr import methods as M
from spr.fissure_meniscus import fissure_blocks, meniscus_fissure_blocks

name = sys.argv[1]
t0 = time.time()
c = load(name)
P = Prep(c)
out = {}

fb_pure, _, _ = fissure_blocks(P, include_genes=False)
for k, X in fb_pure:
    out[f"fissure.{k}"] = X.astype(np.float32)

fb_full, ct_g, f_st = fissure_blocks(P, include_genes=True)
for k, X in fb_full:
    out[f"fissure_full.{k}"] = X.astype(np.float32)
G_all, _ = M.gene_table(P)
out["sparse_fis.G_all"] = G_all.astype(np.float32)
if ct_g is not None:
    out["sparse_fis.ct_genes"] = ct_g.astype(np.float32)
if f_st is not None:
    out["sparse_fis.fine_states"] = f_st.astype(np.float32)

if not (c.meta.get("normalized") or c.meta.get("logged")):
    mb, X_men, m_pb_all, m_ct_g, m_f_st = meniscus_fissure_blocks(P)
    for k, X in mb:
        out[f"meniscus_fissure.{k}"] = X.astype(np.float32)
    out["sparse_men.pb_all"] = m_pb_all.astype(np.float32)
    if m_ct_g is not None:
        out["sparse_men.ct_genes"] = m_ct_g.astype(np.float32)
    if m_f_st is not None:
        out["sparse_men.fine_states"] = m_f_st.astype(np.float32)
    os.makedirs("runs/emb", exist_ok=True)
    np.savez(f"runs/emb/{name}_meniscus.npz", E=X_men.astype(np.float32))

os.makedirs("runs/blocks", exist_ok=True)
tmp = f"runs/blocks/.{name}.fm_tmp.npz"
np.savez(tmp, **out)
os.replace(tmp, f"runs/blocks/{name}.extra_fissure_meniscus.npz")
print(f"saved {name} ({len(out)} arrays) in {time.time() - t0:.1f}s", flush=True)
