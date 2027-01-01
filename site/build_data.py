"""python3 site/build_data.py   Writes site/data.js (window.DATA) for the benchmark page from results/v2.csv, the cohort
folders and the curated display text below. Only what the page shows is written. Re-run after new results, then republish data.js."""
import json, re, os, sys, numpy as np, pandas as pd
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
# cohort: (display name, disease / setting, tissue, what is predicted (class 1 vs class 0), task group, timing, flag or '')
C = {
 'aml_gse279904': ('AML induction', 'Acute myeloid leukemia, induction chemotherapy', 'Bone marrow', 'Complete remission vs refractory', 'response', 'post', 'Sampled after treatment, so the sample may reflect the response. Cells were called by us from unfiltered matrices.'),
 'breast_griffiths_2021': ('FELINE breast', 'ER+ breast cancer, letrozole with or without ribociclib (FELINE trial)', 'Tumour, single nucleus', 'Responder vs non-responder', 'response', 'pre', 'Only the cancer cells are released, so there is no microenvironment.'),
 'cart_li_2023': ('Lymphoma CAR-T, Li', 'Lymphoma, axi-cel CAR-T (includes the Deng 2020 patients)', 'CAR-T infusion product', 'Responder vs non-responder at 3 months', 'response', 'pre', ''),
 'covid_bost_2021': ('COVID, Bost', 'Severe COVID-19 in hospital', 'Blood', 'Survived vs died', 'outcome', 'na', 'Quality metrics alone (cell count, depth) reach an AUROC above 0.7 here.'),
 'covid_combat_2022': ('COVID, COMBAT', 'COVID-19', 'Blood', 'Severe or critical vs mild', 'severity', 'na', ''),
 'covid_flu_icu_gse178404': ('ICU COVID and flu', 'Critically ill COVID-19 and influenza patients', 'PBMC', 'Survived vs died', 'outcome', 'na', 'Outcome is almost fully confounded with disease: all influenza patients survived and most COVID-19 patients died.'),
 'covid_gse165080': ('COVID, GSE165080', 'COVID-19', 'PBMC', 'Severe vs moderate', 'severity', 'na', 'Nearly every method scores above 0.9 here, which points to a batch effect aligned with the label.'),
 'covid_ifn_2021': ('COVID, van der Wijst', 'COVID-19 in-patients at enrolment', 'PBMC', 'Severe or critical vs moderate', 'severity', 'na', ''),
 'covid_ren_2021': ('COVID, Ren', 'COVID-19 during disease progression', 'PBMC', 'Severe or critical vs mild or moderate', 'severity', 'na', 'Fresh versus frozen processing is associated with severity: that one covariate reaches an AUROC of about 0.76.'),
 'covid_slowikowski_2026': ('COVID emergency dept', 'COVID-19 at emergency-department enrolment', 'Blood, CD45+ PBMC', 'Death or ventilation within 28 days vs milder course', 'outcome', 'na', 'The severity cut was chosen by us; the data have no accompanying paper yet.'),
 'covid_stephenson_2021': ('COVID, Stephenson', 'COVID-19, first sample', 'Blood', 'Severe or critical vs milder', 'severity', 'na', ''),
 'ad_dharshini_2026': ('Alzheimer cortex', 'Alzheimer\'s disease neuropathology, post-mortem', 'Prefrontal cortex, neuron-enriched nuclei', 'High neuropathology (Braak V-VI) vs intermediate or low', 'stage', 'na', 'A post-mortem pathology grade, not a clinical outcome. Age is associated with the label (under 70: 9 of the lower-grade donors, 2 of the high-grade), and the class 0 group mixes intermediate and low pathology by our own cut.'),
 'ad_seaad_mtg': ('Alzheimer dementia, SEA-AD', 'Alzheimer\'s disease and ageing, post-mortem (Seattle Alzheimer\'s Disease Brain Cell Atlas)', 'Middle temporal gyrus, single nuclei', 'Dementia vs no dementia in life', 'diagnosis', 'na', 'Tissue quality follows the label: quality metrics alone reach an AUROC of about 0.75 here, so part of every score may be tissue quality and not disease. At most 1,000 nuclei per donor are used.'),
 'ibd_taurus_thomas_2024': ('IBD anti-TNF, TAURUS', 'Crohn\'s disease and ulcerative colitis, adalimumab as first biologic', 'Gut mucosal biopsy', 'Remission vs no remission', 'response', 'pre', 'The first processing batch, the only one on 10x v3 chemistry, holds 1 remission and 7 non-remission patients, and remission is more frequent in Crohn\'s disease (10 of 16) than in ulcerative colitis (6 of 20).'),
 'cd_li_2024': ('Crohn\'s activity', 'Crohn\'s disease, terminal ileum', 'Terminal-ileum biopsy', 'Histologically active vs inactive disease', 'severity', 'na', 'A tissue-state label read from the same kind of specimen, so a high score is expected. Medication, sex and age per patient were not read.'),
 'mm_zada_2026': ('Myeloma stage, Zada', 'Newly diagnosed multiple myeloma and its precursor conditions', 'Bone marrow, plasma-cell gate', 'Myeloma vs MGUS or smouldering myeloma', 'stage', 'na', 'A disease-stage label: the malignant plasma-cell content is close to its definition. 8 of the 28 myeloma patients come from sites with no precursor patient. The paper could not be read; the cohort is described from the data deposit. The matrix includes 92 ERCC spike-in rows (3.4% of counts).'),
 'mm_bergiers_2025': ('Myeloma stage, Bergiers', 'Newly diagnosed multiple myeloma and its precursor conditions', 'Bone marrow mononuclear cells', 'Myeloma vs MGUS or smouldering myeloma', 'stage', 'na', 'A disease-stage label: the plasma-cell fraction is close to its definition, so a high score is expected. The cut between myeloma and its precursors is ours.'),
 'fluvax_gong_2025': ('Flu-vaccine antibody response', 'Healthy adults, 2020-2021 influenza vaccine', 'PBMC', 'High vs low antibody responder to the B/Phuket strain', 'response', 'pre', 'Healthy adults and an antibody response, not a clinical outcome. Only the highest and lowest quartiles of 90 subjects are used. Age group tracks the label (young adults 15 high / 5 low, older adults 7 / 17), so age alone predicts part of it.'),
 'escc_zhao_2026': ('Oesophageal chemo-immunotherapy', 'Oesophageal squamous cell carcinoma, neoadjuvant chemo-immunotherapy', 'Tumour biopsy', 'Pathological responder (Mandard grade 1-2) vs non-responder', 'response', 'pre', 'No batch, library or date field is released, so a technical confound cannot be checked. 11 of the 52 patients in the study had chemotherapy alone and cannot be separated in the file.'),
 'icb_alvarez_breckenridge': ('Melanoma brain mets', 'Melanoma brain metastases, checkpoint blockade', 'Tumour', 'Favourable vs unfavourable outcome', 'response', 'mixed', 'Smart-seq2, mostly post-treatment samples; the number of cells per sample alone reaches an AUROC of about 0.80.'),
 'icb_bassez': ('Breast anti-PD-1, Bassez', 'Breast cancer, anti-PD-1', 'Tumour', 'Favourable vs unfavourable outcome (T-cell expansion, a surrogate)', 'response', 'mixed', 'The number of cells per sample alone reaches an AUROC of about 0.75.'),
 'icb_pozniak': ('Melanoma, Pozniak', 'Melanoma, checkpoint blockade', 'Tumour, malignant cells only', 'Favourable vs unfavourable outcome', 'response', 'mixed', 'Only malignant cells are available, and the 10x chemistry (3 prime or 5 prime) is associated with the label.'),
# excluded 2026-12-27: 14 patients (7 per class), below the 20-patient minimum; its first conversion also dropped cells by outcome
# (icb_yost_r2 restores them, but malignant cells then appear only in non-responders' pre-treatment samples)
# 'icb_yost': ('Skin cancer, Yost', 'Basal cell carcinoma, anti-PD-1', 'Tumour', 'Favourable vs unfavourable outcome', 'response', 'mixed', 'Found in review: our conversion dropped malignant cells from four non-responders only. The cohort will be rebuilt and rerun; treat its numbers as provisional.'),
 'imid_jimenez_gracia_2026': ('Inflammation Atlas', 'Six immune-mediated inflammatory diseases on therapy', 'PBMC', 'Responder vs non-responder', 'response', 'post', 'Patients were already on treatment at sampling and the therapy is named for only 32 of 208.'),
 'ipf_adams_2020': ('IPF lung', 'Idiopathic pulmonary fibrosis', 'Lung tissue', 'IPF vs control', 'diagnosis', 'na', ''),
 'lbcl_cheloni_2025': ('Lymphoma CAR-T, Cheloni', 'Large B-cell lymphoma, axi-cel CAR-T (ZUMA-1)', 'PBMC at leukapheresis', 'Durable remission beyond 1 year vs relapse or refractory', 'response', 'pre', 'The 10x chip is partly aligned with outcome.'),
 'lbcl_gurevich_shapiro_2025': ('Lymphoma CAR-T, Gurevich-Shapiro', 'CD19 CAR-T therapy', 'CD45+ PBMC at leukapheresis', 'Responder vs non-responder at 3 months', 'response', 'pre', ''),
 'luad_kim_2020': ('Lung adenocarcinoma stage', 'Lung adenocarcinoma', 'Tumour and metastases', 'Stage III-IV vs stage I-II', 'stage', 'na', 'Stage is confounded with tissue: every early-stage sample is a resected primary tumour.'),
 'lupus_perez_2022': ('Lupus', 'Systemic lupus erythematosus', 'PBMC', 'Lupus vs healthy', 'diagnosis', 'na', 'Processing batch is confounded with the label.'),
 'meso_chin_2025': ('Mesothelioma, DREAM', 'Pleural mesothelioma, durvalumab plus chemotherapy', 'PBMC', 'Progression-free at 6 months vs not', 'response', 'pre', ''),
 'mm_idecel_gse277937': ('Myeloma ide-cel', 'Multiple myeloma, ide-cel BCMA CAR-T', 'CAR-T infusion product', 'Durable vs non-durable response at 9 months', 'response', 'pre', 'The sample is the manufactured product, not patient tissue; the label codes were not confirmed against the paper.'),
 'nsclc_liu_2025': ('NSCLC neoadjuvant, GSE243013', 'Non-small-cell lung cancer, neoadjuvant chemo-immunotherapy', 'Surgical specimen, immune cells', 'Major pathological response vs not', 'response', 'post', 'Sampled after treatment, so the sample may reflect the response.'),
 'nsclc_pbmc_zenodo_24585234': ('NSCLC blood', 'Non-small-cell lung cancer, anti-PD-(L)1', 'PBMC', 'Clinical benefit vs none', 'response', 'pre', 'Raw counts are not released; they were recovered by inverting the normalisation. The deposit and the paper on the same patients (Kim et al., J Immunother Cancer 2023) name the two classes the opposite way round; the score is the same either way, but the direction of any signal in this cohort is unknown.'),
# excluded 2026-12-27: 27 of its 45 patients are also in nsclc_liu_2025 (same libraries)
# 'nsclc_zhang_2024': ('NSCLC neoadjuvant, Zhang', 'Non-small-cell lung cancer, neoadjuvant anti-PD-1 plus chemotherapy', 'Resected tumour', 'Major pathological response vs not', 'response', 'post', 'Found in review: 27 of these 45 patients are also in the NSCLC neoadjuvant GSE243013 cohort. Sampled after treatment.'),
 'sade_feldman_2018': ('Melanoma, Sade-Feldman', 'Melanoma, checkpoint blockade', 'Tumour', 'Responding vs non-responding lesion', 'response', 'mixed', 'Released as log TPM, not counts. Samples are lesions: four patients have lesions with different labels. Quality metrics alone reach an AUROC of about 0.75.'),
 'tb_nathan_2021': ('TB progression', 'Tuberculosis', 'Memory T cells', 'Former progressor vs control', 'diagnosis', 'na', 'Sampled years after disease. The matrix includes 31 antibody (CITE-seq) features that carry 24% of the counts; every row except composition and the foundation-model embeddings reads them alongside RNA.'),
 'tnbc_comino_mendez_2026': ('TNBC blood', 'Early triple-negative breast cancer, pembrolizumab-based neoadjuvant therapy', 'PBMC', 'Pathological complete response vs not', 'response', 'pre', ''),
 'tnbc_yan_2026': ('TNBC tumour, Yan', 'Triple-negative breast cancer, neoadjuvant chemotherapy', 'Tumour', 'Pathological complete response vs residual disease', 'response', 'pre', ''),
}
# cohort: (disease area, therapy class, sample type) for the overview figure
TAX = {'fluvax_gong_2025': ('Infection', 'Vaccine', 'Blood'), 'cd_li_2024': ('Autoimmune and inflammatory', 'None (observational)', 'Gut biopsy'), 'mm_zada_2026': ('Blood cancer', 'None (observational)', 'Bone marrow'), 'mm_bergiers_2025': ('Blood cancer', 'None (observational)', 'Bone marrow'), 'escc_zhao_2026': ('Solid tumour', 'Chemo-immunotherapy', 'Tumour'),
 'ad_seaad_mtg': ('Neurodegeneration', 'None (observational)', 'Brain tissue'), 'ad_dharshini_2026': ('Neurodegeneration', 'None (observational)', 'Brain tissue'), 'ibd_taurus_thomas_2024': ('Autoimmune and inflammatory', 'Anti-TNF', 'Gut biopsy'),
 'aml_gse279904': ('Blood cancer', 'Chemotherapy', 'Bone marrow'), 'breast_griffiths_2021': ('Solid tumour', 'Endocrine and targeted', 'Tumour'), 'cart_li_2023': ('Blood cancer', 'CAR-T', 'Cell product'),
 'covid_bost_2021': ('Infection', 'None (observational)', 'Blood'), 'covid_combat_2022': ('Infection', 'None (observational)', 'Blood'), 'covid_flu_icu_gse178404': ('Infection', 'None (observational)', 'Blood'),
 'covid_gse165080': ('Infection', 'None (observational)', 'Blood'), 'covid_ifn_2021': ('Infection', 'None (observational)', 'Blood'), 'covid_ren_2021': ('Infection', 'None (observational)', 'Blood'),
 'covid_slowikowski_2026': ('Infection', 'None (observational)', 'Blood'), 'covid_stephenson_2021': ('Infection', 'None (observational)', 'Blood'), 'icb_alvarez_breckenridge': ('Solid tumour', 'Checkpoint blockade', 'Tumour'),
 'icb_bassez': ('Solid tumour', 'Checkpoint blockade', 'Tumour'), 'icb_pozniak': ('Solid tumour', 'Checkpoint blockade', 'Tumour'), 'icb_yost': ('Solid tumour', 'Checkpoint blockade', 'Tumour'),
 'imid_jimenez_gracia_2026': ('Autoimmune and inflammatory', 'Not specified', 'Blood'), 'ipf_adams_2020': ('Lung fibrosis', 'None (observational)', 'Lung tissue'), 'lbcl_cheloni_2025': ('Blood cancer', 'CAR-T', 'Blood'),
 'lbcl_gurevich_shapiro_2025': ('Blood cancer', 'CAR-T', 'Blood'), 'luad_kim_2020': ('Solid tumour', 'None (observational)', 'Tumour'), 'lupus_perez_2022': ('Autoimmune and inflammatory', 'None (observational)', 'Blood'),
 'meso_chin_2025': ('Solid tumour', 'Chemo-immunotherapy', 'Blood'), 'mm_idecel_gse277937': ('Blood cancer', 'CAR-T', 'Cell product'), 'nsclc_liu_2025': ('Solid tumour', 'Chemo-immunotherapy', 'Tumour'),
 'nsclc_pbmc_zenodo_24585234': ('Solid tumour', 'Checkpoint blockade', 'Blood'), 'nsclc_zhang_2024': ('Solid tumour', 'Chemo-immunotherapy', 'Tumour'), 'sade_feldman_2018': ('Solid tumour', 'Checkpoint blockade', 'Tumour'),
 'tb_nathan_2021': ('Infection', 'None (observational)', 'Blood'), 'tnbc_comino_mendez_2026': ('Solid tumour', 'Chemo-immunotherapy', 'Blood'), 'tnbc_yan_2026': ('Solid tumour', 'Chemotherapy', 'Tumour')}
# cohorts whose label is aligned with a technical or design covariate (batch, chemistry, tissue, cell count, disease mix): the flag text says which
# "Technical confound": batch, chemistry or sample handling is aligned with the label in the metadata the study released. The other
# flagged cohorts (quality metrics predict the label, or the label follows the study design) carry a caveat only (owner, 2026-12-27).
CONF = {'lupus_perez_2022', 'covid_ren_2021', 'icb_pozniak', 'ibd_taurus_thomas_2024', 'lbcl_cheloni_2025'}
assert CONF <= set(C) and all(C[c][6] for c in CONF)
PROPOSED = 'ours_v3'; MAINT = ('ours_v3', 'ours_v4')   # rows badged 'from maintainer' (owner, 2026-12-28); PROPOSED drives the hero animation and the block chart
HERO = ['covid_combat_2022', 'tnbc_yan_2026', 'cart_li_2023']   # an easy, a middling and a near-chance cohort, none of them marked
# longer text and links for the method panel; links.json holds identifiers that were opened and confirmed
MORE = {
 'pseudobulk': 'Sum every cell of a patient into one expression profile, log-normalise, keep the 2,000 variable genes, and fit an L2 logistic regression. It ignores which cell each read came from. It is the reference row because it is the first thing anyone would try.',
 'composition': 'Count the fraction of each annotated cell type per patient and take centred log-ratios. It uses no expression inside a cell type at all, so it measures how much of the label is carried by who is present.',
 'pca_mean+tabpfn': 'Built with PriorLabs-TabPFN (TabPFN v2 classifier weights, Prior Labs License 1.1; Hollmann et al., Nature 2025). The model is pretrained on synthetic tables and is used as released: 8 ensemble members, no tuning, fitted on the training patients of each fold. It was pretrained for at most 500 features, so wider representations are reduced with a PCA fitted on the training patients.',
 'composition+tabpfn': 'Built with PriorLabs-TabPFN (TabPFN v2 classifier weights, Prior Labs License 1.1; Hollmann et al., Nature 2025). The model is pretrained on synthetic tables and is used as released: 8 ensemble members, no tuning, fitted on the training patients of each fold. It was pretrained for at most 500 features, so wider representations are reduced with a PCA fitted on the training patients.',
 'ct_pca_concat+tabpfn': 'Built with PriorLabs-TabPFN (TabPFN v2 classifier weights, Prior Labs License 1.1; Hollmann et al., Nature 2025). The model is pretrained on synthetic tables and is used as released: 8 ensemble members, no tuning, fitted on the training patients of each fold. It was pretrained for at most 500 features, so wider representations are reduced with a PCA fitted on the training patients.',
 'pseudobulk+tabpfn': 'Built with PriorLabs-TabPFN (TabPFN v2 classifier weights, Prior Labs License 1.1; Hollmann et al., Nature 2025). The model is pretrained on synthetic tables and is used as released: 8 ensemble members, no tuning, fitted on the training patients of each fold. It was pretrained for at most 500 features, so wider representations are reduced with a PCA fitted on the training patients.',
 'simple_all+tabpfn': 'Built with PriorLabs-TabPFN (TabPFN v2 classifier weights, Prior Labs License 1.1; Hollmann et al., Nature 2025). The model is pretrained on synthetic tables and is used as released: 8 ensemble members, no tuning, fitted on the training patients of each fold. It was pretrained for at most 500 features, so wider representations are reduced with a PCA fitted on the training patients.',
 'pulsar_all': 'PULSAR (Pang et al.; MIT licence) takes the UCE 33-layer embeddings of 1,024 cells of a donor and returns the encoder output at its CLS position. We follow the reference inference (one seeded draw, no normalisation, no averaging over draws) with one departure: our stored UCE embeddings hold at most 500 cells per sample, so every sample is filled to 1,024 by drawing with replacement, which is the authors\' rule for small donors applied to all. Run in full precision on CPU; on a sample of donors this agrees with the reference half-precision path to a cosine above 0.9999. Pretraining corpus per the model card: CZ CELLxGENE Census (2023-07-25), 36.2 million cells from 6,807 samples; whether any cohort here is part of it was not verified. The label-aligned checkpoint was not used.',
 'pulsar_pbmc': 'PULSAR (Pang et al.; MIT licence) takes the UCE 33-layer embeddings of 1,024 cells of a donor and returns the encoder output at its CLS position. We follow the reference inference (one seeded draw, no normalisation, no averaging over draws) with one departure: our stored UCE embeddings hold at most 500 cells per sample, so every sample is filled to 1,024 by drawing with replacement, which is the authors\' rule for small donors applied to all. Run in full precision on CPU; on a sample of donors this agrees with the reference half-precision path to a cosine above 0.9999. Pretraining corpus per the model card: CZ CELLxGENE Census (2023-07-25), 36.2 million cells from 6,807 samples; whether any cohort here is part of it was not verified. The label-aligned checkpoint was not used.',
 'pca_mean': 'Average the 30 principal components over all cells of a patient. Same information as pseudobulk projected to 30 numbers; the gap between the two rows is what that projection loses.',
 'ct_pca_concat': 'Average the principal components inside each annotated cell type and concatenate. One classifier sees all cell types at once.',
 'ctpca_fc+f': 'The mean of the principal components per cell type, with one classifier per cell type and one for composition. The classifiers\' predictions are averaged with weights learned inside the training fold.',
 'ours_v3': 'From the benchmark\'s maintainers. Cells are grouped at 4, 8, 16 and 32 data-driven clusters. At each resolution the patient is described by the composition of the groups and by how each group\'s expression state departs from the cohort, shrunk towards zero when the group has few cells. Pathway-level shifts and ten gene-level features chosen inside the training fold are added. Every block gets its own small logistic regression and the predictions are combined. It uses no pretrained model.',
 'mil_max': 'A small network embeds each cell, the patient is the element-wise maximum over cells, and a linear layer predicts the label. Trained end to end on the training patients of each fold.',
 'mil_mean': 'As max pooling, with the mean over cells.',
 'mil_abmil': 'Attention-based multiple-instance learning: a network scores each cell, the scores become weights, and the patient is the weighted mean of cell embeddings.',
 'mil_gated': 'Attention MIL with the gated attention variant from the same paper.',
 'mil_clam': 'Attention MIL with an added instance-level clustering loss on the most and least attended cells.',
 'mil_dsmil': 'Dual-stream MIL: a max-pooled instance stream and an attention stream that scores every cell by similarity to the critical instance.',
 'mil_dtfd': 'Double-tier MIL: the bag is split into pseudo-bags, each distilled to a feature, and a second tier attends over those.',
 'mil_acmil': 'Attention MIL with several attention branches and stochastic masking of the top-attended instances.',
 'mil_trans': 'Self-attention over a subsample of the cells followed by a class token.',
 'sc_scrat': 'A transformer over sampled cells with mixup of patients, written for COVID-19 phenotype prediction.',
 'sc_cloudpred': 'Fits a Gaussian mixture to the cells and predicts from each patient\'s mixture weights, trained end to end.',
 'sc_hier_cta': 'Attention within each annotated cell type, then attention across cell types.',
 'gloscope': 'Represents each patient as a density over cells in a low-dimensional space and compares patients by a divergence between densities. The distance matrix is embedded and read out with the standard classifier.',
 'pilot': 'Optimal-transport (Wasserstein) distance between patients\' cluster compositions, embedded and read out with the standard classifier.',
 'cna': 'Co-varying neighbourhood analysis: abundance of each patient in small neighbourhoods of the cell graph, reduced to principal components.',
 'scslide': 'Chooses landmark cells, counts each patient\'s cells near every landmark, and embeds the count profile with a diffusion map.',
 'scitd': 'Builds a patient x cell type x gene tensor of pseudobulk and factorises it (Tucker decomposition) into donor scores.',
 'precise': 'Gives every cell its patient\'s label, selects genes inside the fold, trains boosted trees on cells, and averages cell predictions per patient.',
 'kme': 'Maps every cell through random Fourier features and averages, which approximates a kernel mean embedding of the patient\'s cell distribution.',
 'clinical': 'The bar a single-cell method has to beat to be worth a biopsy. Uses whatever the public deposit records about the patient at sampling, with the standard classifier. Most cohorts release only age and sex; one has routine blood tests (COVID, Slowikowski) and one has tumour stage before treatment (NSCLC, Liu). It is therefore weaker than what a clinician would have.',
 'qc': 'Number of cells, sequencing depth, detected genes and mitochondrial fraction per patient. No biology. A cohort where this row scores well has a technical confound.',
}
FMMORE = {'Geneformer V2-104M, <cls> embedding': 'The same frozen Geneformer V2-104M checkpoint, with the cell embedding read from the <cls> token, which is the default of the authors\' extraction code for V2, in place of the mean over gene tokens.',
 'Geneformer V2-104M': 'Geneformer encodes a cell as its genes ranked by expression and is pretrained with masked-gene prediction. Cell embeddings come from the frozen model; at most 500 cells per sample are embedded.',
 'Geneformer V1-10M': 'The first Geneformer release. Cell embeddings come from the frozen model; at most 500 cells per sample are embedded.', 'Geneformer V2-316M': 'The larger Geneformer V2-104M checkpoint, frozen; at most 500 cells per sample.',
 'Geneformer V2-104M CLcancer': 'The Geneformer V2-104M checkpoint further pretrained on cancer cells, frozen; at most 500 cells per sample.',
 'scGPT (whole-human)': 'scGPT is a generative transformer over binned expression values. Cell embeddings come from the frozen whole-human checkpoint; at most 500 cells per sample.',
 'UCE 33-layer': 'Universal Cell Embeddings, the 33-layer model, used zero-shot; at most 500 cells per sample.',
 'UCE 4-layer': 'Universal Cell Embeddings represents genes by protein-language-model embeddings and is used zero-shot. This is the 4-layer model; at most 500 cells per sample.',
 'scVI (Census 2024-02-12)': 'The scVI variational autoencoder trained on the CELLxGENE Census, used as a frozen encoder. About half of its gene set is present in typical 10x data.'}
LINKS = json.load(open('site/links.json')) if os.path.exists('site/links.json') else {}
FM = {'geneformer_v1': 'Geneformer V1-10M', 'geneformer_v2': 'Geneformer V2-104M', 'geneformer_v2big': 'Geneformer V2-316M', 'geneformer_v2cls': 'Geneformer V2-104M, <cls> embedding', 'geneformer_v2cancer': 'Geneformer V2-104M CLcancer', 'scgpt': 'scGPT (whole-human)', 'uce4': 'UCE 4-layer', 'uce33': 'UCE 33-layer', 'scvi_census': 'scVI (Census 2024-02-12)'}
MIL = {'mil_mean': 'Mean-pooling network', 'mil_max': 'Max-pooling network', 'mil_abmil': 'Attention MIL', 'mil_gated': 'Gated attention MIL', 'mil_clam': 'CLAM', 'mil_dsmil': 'DSMIL', 'mil_dtfd': 'DTFD-MIL',
       'mil_acmil': 'ACMIL', 'mil_trans': 'Transformer MIL', 'sc_scrat': 'ScRAT', 'sc_hier_cta': 'Hierarchical cell-type attention', 'sc_hier_ha': 'Hierarchical attention', 'sc_cloudpred': 'CloudPred',
       'mil_ctatt': 'Cell-type attention MIL', 'mil_ctcat': 'Cell-type attention MIL, concatenated', 'mil_abmil_comp': 'Attention MIL + composition', 'sc_protocell': 'ProtoCell4P', 'sc_protocell_noct': 'ProtoCell4P, no cell-type loss',
       'sc_scmild': 'scMILD', 'mil_mixmil': 'MixMIL', 'mil_abmil_recipe': 'Attention MIL + RECIPE', 'mil_abmil_recipe_sel': 'Attention MIL + RECIPE, selected', 'mil_abmil_aem': 'Attention MIL + AEM', 'sc_cellcnn': 'CellCnn'}
SP = {'path': 'PCA + pathways', 'hvg': 'genes'}
NAMED = {  # id: (name, family, input space, one-line description)
 'pseudobulk': ('Pseudobulk', 'simple', 'genes', 'Mean expression of the variable genes over all of a patient\'s cells.'),
 'composition': ('Cell-type composition', 'simple', 'cell types', 'Log-ratio of cell-type proportions.'),
 'pca_mean': ('Mean of cells', 'simple', 'PCA', 'Mean of the 30 principal components over all cells.'),
 'ct_pseudobulk': ('Pseudobulk per cell type', 'simple', 'genes', 'Mean expression within each cell type, concatenated.'),
 'ct_pseudobulk_comp+f': ('Pseudobulk per cell type + composition, late fusion', 'simple', 'genes', 'One classifier per block, predictions averaged.'),
 'ct_pca_concat': ('Mean per cell type', 'simple', 'PCA', 'Mean of the principal components within each cell type, concatenated.'),
 'ctpca_fc+f': ('Mean per cell type + composition, late fusion', 'simple', 'PCA', 'One classifier per cell type and one for composition, predictions averaged.'),
 'simple_all': ('All simple blocks, one model', 'simple', 'PCA + genes', 'Pseudobulk, composition and per-cell-type means in one classifier.'),
 'simple_all+f': ('All simple blocks, late fusion', 'simple', 'PCA + genes', 'Pseudobulk, composition and per-cell-type means, one classifier each, predictions averaged.'),
 'pseudobulk+rf': ('Pseudobulk, random forest', 'simple', 'genes', 'Random forest in place of logistic regression.'),
 'pseudobulk+gb': ('Pseudobulk, boosted trees', 'simple', 'genes', 'Gradient boosting in place of logistic regression.'),
 'pulsar_all': ('PULSAR all-tissue, donor embedding', 'fm', 'PULSAR', 'A donor-level foundation model: a transformer over 1,024 UCE 33-layer cell embeddings that outputs one 512-number embedding per sample, read out with the standard classifier. Used as released, no fine-tuning.'),
 'pulsar_pbmc': ('PULSAR PBMC, donor embedding', 'fm', 'PULSAR', 'A donor-level foundation model: a transformer over 1,024 UCE 33-layer cell embeddings that outputs one 512-number embedding per sample, read out with the standard classifier. Used as released, no fine-tuning. This checkpoint was further pretrained on blood and is run here on every tissue.'),
 'pca_tail': ('Tails of cells', 'simple', 'PCA', '5th and 95th percentile of each of the 30 principal components over a patient\'s cells.'),
 'pca_mean+tabpfn': ('Mean of cells, TabPFN', 'simple', 'PCA', 'TabPFN v2, a pretrained tabular model, in place of logistic regression; library defaults, no tuning.'),
 'composition+tabpfn': ('Cell-type composition, TabPFN', 'simple', 'cell types', 'TabPFN v2, a pretrained tabular model, in place of logistic regression; library defaults, no tuning.'),
 'ct_pca_concat+tabpfn': ('Mean per cell type, TabPFN', 'simple', 'PCA', 'TabPFN v2, a pretrained tabular model, in place of logistic regression; library defaults, no tuning.'),
 'pseudobulk+tabpfn': ('Pseudobulk, TabPFN', 'simple', 'genes', 'TabPFN v2, a pretrained tabular model, in place of logistic regression; library defaults, no tuning. The 2,000 genes are first reduced to at most 50 principal components fitted on the training patients.'),
 'simple_all+tabpfn': ('All simple blocks, TabPFN', 'simple', 'mixed', 'TabPFN v2, a pretrained tabular model, in place of logistic regression; library defaults, no tuning. Wide tables are first reduced to at most 50 principal components fitted on the training patients.'),
 'mil_ens3': ('Max, mean and attention pooling, averaged', 'mil', 'PCA', 'Rank average, inside each test fold, of the predictions of the max-pooling, mean-pooling and attention networks.'),
 'ctgene_de': ('Cell type x gene, differential selection', 'simple', 'genes', 'Mean expression of 2,000 genes in every cell type. Inside each training fold the features that differ most between the classes (moderated t statistic) are kept, 10, 30 or 100 of them, and a logistic regression is fitted. Rules were fixed before the first run.'),
 'ctpath': ('Cell type x pathway', 'simple', 'genes', 'Mean Hallmark pathway score of every cell type, one table, logistic regression.'),
 'ctpath+f': ('Cell type x pathway, one model per cell type', 'simple', 'genes', 'Mean Hallmark pathway score of every cell type, one classifier per cell type, predictions combined.'),
 'finestate_gene_de': ('Fine cell state x gene, differential selection', 'simple', 'genes', 'As the cell type x gene row, with 32 and 64 data-driven cell states in place of cell types and 200 genes.'),
 'finestate_gene+f': ('Fine cell state x gene, one model per state', 'simple', 'genes', 'Mean expression of 200 genes in 32 and 64 data-driven cell states, one classifier per state, predictions combined.'),
 'ctgene_pair': ('Cell type x gene pairs', 'simple', 'genes', 'Differences between two genes inside the same cell type, chosen inside each training fold in the manner of top-scoring pairs.'),
 'ours_v1+tabpfn': ('Multi-resolution blocks (dense only), TabPFN', 'blocks', 'PCA', 'TabPFN v2, a pretrained tabular model, in place of logistic regression on the dense blocks; library defaults, no tuning. Built with PriorLabs-TabPFN.'),
 'best_gene': ('Best single gene', 'simple', 'genes', 'The one gene chosen inside each training fold.'),
 'best10_genes': ('Best 10 genes', 'simple', 'genes', 'Ten genes chosen inside each training fold.'),
 'best10_ctgenes': ('Best 10 cell type x gene features', 'simple', 'genes', 'Ten features chosen inside each training fold.'),
 'best10_any': ('Best 10 features of any kind', 'simple', 'genes', 'Ten features from genes, cell type x gene, states and composition, chosen inside each training fold.'),
 'clinical': ('Clinical variables only', 'simple', 'none', 'No sequencing data: the clinical fields each deposit releases per patient, such as age, sex, comorbidities, stage, treatment or routine labs. Fields differ by cohort, and 8 cohorts release none.'),
 'qc': ('Quality metrics only', 'simple', 'none', 'Cell count, depth and similar technical covariates. A method near this row has learned nothing biological.'),
 'pca~cellmlp': ('Per-cell MLP, averaged', 'mil', 'PCA', 'Each cell is given its patient\'s label; cell predictions are averaged.'),
 'ours_v4': ('Blocks + bag networks', 'blocks', 'PCA + genes', 'The multi-resolution blocks vote with two more members, a max-pooling and an attention-pooling network over the patient\'s cells. Each member\'s weight is set inside the training folds. Rules were fixed before the first run.'),
 'ours_v3': ('Multi-resolution blocks', 'blocks', 'PCA + genes', 'Each patient described at several resolutions, one small classifier per block, predictions combined.'),
 'gloscope': ('GloScope', 'samplerep', 'PCA', 'Divergence between per-patient cell densities.'),
 'pilot': ('PILOT', 'samplerep', 'PCA', 'Optimal-transport distance between patients.'),
 'kme': ('Kernel mean embedding', 'samplerep', 'PCA', 'Random-feature mean embedding of each patient\'s cells.'),
 'mfa_ct': ('MOFAcell-style factors', 'samplerep', 'genes', 'Joint factorisation of per-cell-type pseudobulk.'),
 'cna': ('CNA neighbourhood abundance', 'samplerep', 'PCA', 'Principal components of neighbourhood abundance.'),
 'scslide': ('scSLIDE', 'samplerep', 'PCA', 'Landmark-density embedding, label-free form.'),
 'scslide_pls': ('scSLIDE + PLS', 'samplerep', 'PCA + genes', 'Landmark-density embedding with its supervised step fitted inside the fold.'),
 'scitd': ('scITD-style tensor factors', 'samplerep', 'genes', 'Tucker decomposition of patient x cell type x gene.'),
 'precise': ('PRECISE', 'mil', 'genes', 'Boosted trees on cells with gene selection inside the fold; cell predictions averaged.'),
 'pumap_mean': ('Parametric UMAP, mean of cells', 'samplerep', 'PCA', 'Mean of a learned 2-D-style embedding.'),
 'pumap_ctfc+f': ('Parametric UMAP, per cell type + composition, late fusion', 'samplerep', 'PCA', ''),
}
def meta(m):
    if m in NAMED: return NAMED[m]
    for t, n in FM.items():
        for suf, lab, d in (('_mean', 'mean of cells', 'Mean of the cell embeddings.'), ('_ct', 'mean per cell type', 'Mean of the cell embeddings within each cell type, concatenated.'),
                            ('_ctfc+f', 'mean per cell type + composition, late fusion', 'One classifier per cell type and one for composition, predictions averaged.'),
                            ('~cellmlp', 'per-cell MLP, averaged', 'Each cell embedding is given its patient\'s label; cell predictions are averaged.'), ('~finetune', 'fine-tuned', 'The model is fine-tuned on the training patients of each fold.')):
            if m == t + suf: return (f'{n}, {lab}', 'fm', n, d)
    k, _, src = m.partition('@'); k, _, tune = k.partition('~')
    if k in MIL and tune in ('', 'tuned'):
        sp = FM.get(src) or SP.get(src) or ('PCA' if not src else None)
        if sp: return (MIL[k] + (', tuned' if tune else ''), 'fm' if src in FM else 'mil', sp, 'Bag-of-cells network on ' + ('the cell embeddings of ' + sp if src in FM else sp) + ('; hyperparameters tuned inside each fold.' if tune else '.'))
    return None
d = pd.read_csv('results/v2.csv'); g = d.groupby(['cohort', 'method']).auc; mu = g.mean().unstack(); sd = g.std().unstack(); nr = g.size().unstack()
coh = [c for c in sorted(C) if c in mu.index]; meths = []
X = pd.read_csv('results/metrics.csv').set_index(['cohort', 'method'])
# The page's primary numbers are computed inside each test fold and averaged (metrics.py): pooling the five folds penalises methods
# whose scores are not on the same scale in every fold. The pooled AUROC of results/v2.csv is kept as a secondary metric.
mu = X['auroc_fold'].unstack().reindex(index=mu.index, columns=mu.columns)
def extra(m, col): return [round(float(X.at[(c, m), col]), 4) if (c, m) in X.index else None for c in coh]
for m in mu.columns:
    x = meta(m)
    if x is None or mu.loc[coh, m].notna().sum() < 2: continue
    k0 = m.partition('@')[0].partition('~')[0]; more = MORE.get(m) or (FMMORE.get(x[2]) if x[1] == 'fm' else None) or MORE.get(k0, '')
    lk = LINKS.get(m) or LINKS.get(k0) or (LINKS.get(x[2]) if x[1] == 'fm' else None) or []
    meths.append(dict(id=m, name=x[0], fam=x[1], space=x[2], desc=x[3], more=more, links=lk, proposed=(m in MAINT), bacc=extra(m, 'bacc_fold'), ap=extra(m, 'ap_fold'), sens=extra(m, 'sens80_fold'), pool=extra(m, 'auroc'), auc=[None if pd.isna(v) else round(float(v), 4) for v in mu.loc[coh, m]], sd=[None if pd.isna(v) else round(float(v), 3) for v in sd.loc[coh, m]]))
cohorts = []
for c in coh:
    s = pd.read_csv(f'data/{c}/samples.csv'); p = s.groupby('patient').label.first(); mj = json.load(open(f'data/{c}/meta.json')); cit = mj.get('citation', '')
    doi = re.search(r'doi:\s*(10\.\d{4,9}/[^\s,;)]+)', cit); cells = int(s.cells.sum()) if 'cells' in s else sum(1 for _ in open(f'data/{c}/cells.csv')) - 1
    cohorts.append(dict(id=c, area=TAX[c][0], therapy=TAX[c][1], sample=TAX[c][2], name=C[c][0], disease=C[c][1], tissue=C[c][2], task=C[c][3], group=C[c][4], timing=C[c][5], flag=C[c][6], conf=c in CONF, cxg='cellxgene' in str(mj.get('source', '')).lower(), prev=round(float(X.loc[c].prevalence.iloc[0]), 4), patients=int(len(p)), pos=int(p.sum()), neg=int((1 - p).sum()), samples=int(len(s)), cells=cells,
                        citation=re.sub(r'\s+', ' ', cit)[:260], doi=doi.group(1).rstrip('.') if doi else '', source=str(mj.get('source', mj.get('accession', '')))[:90]))
hero = []
for c in HERO:
    try:
        z = np.load(f'runs/prep/{c}.npz'); o = np.load(f'results/oof/{c}/{PROPOSED}.npy').mean(0); y = z['y'].astype(int); assert len(o) == len(y)
        Z = z['Z'][:, :2]; Z = (Z - Z.mean(0)) / Z.std(0); r = np.random.default_rng(0); top = np.argsort(-np.bincount(z['types']))[:4]; sc = (o - o.min()) / (o.max() - o.min()); pts = []
        for s in range(len(y)):
            ix = np.flatnonzero(z['sidx'] == s); ix = r.choice(ix, min(28, len(ix)), replace=False)
            pts.append([int(v) for i in ix for v in (np.clip(Z[i, 0] * 60, -120, 120), np.clip(Z[i, 1] * 60, -120, 120), int(np.flatnonzero(top == z['types'][i])[0]) if z['types'][i] in top else 4)])
        hero.append(dict(id=c, name=C[c][0], task=C[c][3], y=[int(v) for v in y], score=[round(float(v), 3) for v in sc], cells=pts))
    except Exception as e: print('hero skipped', c, type(e).__name__, e)
# ---- clinical fields per cohort, and the patient-level interval of the maintainers' methods' lead over them where stage or labs exist ----
def clinical_info():
    sys.path.insert(0, os.getcwd()); from spr import protocol as PR
    LABS = {'crp', 'ldh', 'd_dimer', 'creatinine', 'lymphocytes', 'neutrophils', 'monocytes'}; UP = {'bmi': 'BMI', 'cmv': 'CMV status', 'sofa': 'SOFA score', 'cart_type': 'CAR-T type'}; info = {}
    for c in coh:
        f = f'runs/clinical/{c}.csv'
        if not os.path.exists(f) or 'clinical' not in mu.columns or pd.isna(mu.loc[c, 'clinical']): continue
        k = list(pd.read_csv(f, nrows=1).columns[2:]); kind = 'labs' if LABS & set(k) else 'stage' if any('stage' in x for x in k) else ''
        names = ['age' if x == 'birth_year' else UP.get(x, x.replace('_', ' ')) for x in k if x not in LABS] + (['routine labs'] if kind == 'labs' else []); info[c] = dict(fields=names, kind=kind)
        if not kind: continue
        z = np.load(f'runs/splits/{c}.npz'); info[c]['ci'] = {}
        for m in MAINT:
            if os.path.exists(f'results/oof/{c}/{m}.npy'): r = PR.paired(c, m, 'clinical', z['y'], z['groups'], n_boot=1000); info[c]['ci'][m] = [round(r['lo'], 4), round(r['hi'], 4)]
    return info
out = dict(clinical=clinical_info(), hero=hero, proposed=PROPOSED, built=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'), rows=int(d.cohort.isin(coh).sum()), fits=int(d.cohort.isin(coh).sum()) * 5, cohorts=cohorts, methods=meths, all_methods=int(mu.shape[1]))
open('site/data.js', 'w').write('window.DATA = ' + json.dumps(out, separators=(',', ':')) + ';\n')
print(len(cohorts), 'cohorts', len(meths), 'methods shown of', mu.shape[1], '| patients', sum(c['patients'] for c in cohorts), 'cells', sum(c['cells'] or 0 for c in cohorts), '| bytes', os.path.getsize('site/data.js'))
print('not shown:', sorted(set(mu.columns) - {m['id'] for m in meths}))
