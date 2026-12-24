# Step-by-step implementation and publishing guide

## Phase 0 — Define project scope
Build a radiology literature research assistant that searches real published radiological images and captions, filters by structured UMLS CUI fields, and returns source-grounded evidence. It is not designed for treatment or diagnosis. Real EHR data and patient outcomes are not available in ROCOv2, so a calibrated CT-modality classifier is used as the supervised statistical modeling demonstration.

## Phase 1 — Set up Google Colab
1. Download the repository archive and open https://colab.research.google.com/.
2. Click File → Upload notebook and select Multimodal_Clinical_RAG.ipynb (inside the unzipped repository, or the separate notebook download).
3. Choose Runtime → Change runtime type; choose GPU when available.
4. Run the setup cell. It will use the repository if already present, or prompt for the repository ZIP. Do not use only the notebook without its sibling source files.
5. Run the package installation cell. If a dependency update requires it, restart the runtime, rerun setup/imports, and continue.

## Phase 2 — Acquire data
The notebook calls src.data.prepare_data(600). This downloads the official validation image ZIP (approximately 860 MB) and four metadata files, verifies official MD5 checksums, joins images/captions/concepts/license by image ID and copies only selected source images. Change n to 100–200 for a quicker orientation, or 1,000–2,000 for a more stable experiment. File download size stays the same because the original image archive is fetched regardless of n. Use a Google Drive folder for private checkpoints if the data terms permit.

Expected manifest columns: image_id, caption, cuis, concept_names, pmcid, attribution, article_url, image_path, width, height, target_ct, split. If the record version changes, do not bypass the checksum. Verify the new official files and update the version/checksum deliberately.

## Phase 3 — Exploratory data analysis
Inspect missingness, concept counts, caption lengths, image size and the train/validation/test partitions. The target is whether the manually curated CT CUI C0040405 is present. Review the official mapping and relative prevalence before interpreting results. The data are grouped by PMCID so an article cannot cross partitions.

## Phase 4 — Multimodal embeddings
BiomedCLIP's ViT vision encoder and PubMedBERT-derived text encoder project both inputs into an aligned representation. Each image is preprocessed using the checkpoint transform and each text is tokenized to a context of 256 tokens. Long captions may be truncated. The output vectors are normalized to unit length and saved in the same order as the manifest; image IDs are checked when loading them.

Given vectors u and v, cosine similarity is u·v/(||u|| ||v||). Normalization means their dot product is cosine similarity. Different independent encoders must not be compared by cosine without alignment.

## Phase 5 — Hybrid retrieval
The local Qdrant instance stores two named vectors per training figure: image and text. It runs in-process and is rebuilt from saved embeddings whenever the app restarts, with no external database setup. The same query vector can search either named vector. TF-IDF lexical search finds shared terms; SQLite stores structured metadata and queryable concepts. SQL filters use parameterized values rather than model-generated SQL. RRF score = sum over retrievers of 1/(60 + rank). Fusion avoids assuming cosine and lexical scores have comparable scales.

Production extension: use a persistent remote Qdrant collection with authentication, backups, versioned payloads and observability; enforce data access policies. This starter uses a small local in-memory database.

## Phase 6 — RAG and LangGraph
The graph orchestrates: retrieve → generate/extract → verify citation IDs. It retrieves train-corpus figures and joins them with captions and concept metadata. The optional LLM receives the research question and public caption evidence (not pixel data). Thus generation is grounded by multimodal retrieval, not direct visual diagnosis. The extractive mode works without keys and returns the evidence verbatim with source IDs.

Prompt grounding is not sufficient by itself. The graph verifies that citations refer to supplied records, but does not establish entailment or truth of the generated prose.

## Phase 7 — Statistical modeling
Fit logistic regression using frozen image embeddings plus standardization learned on training data, subset grouped by source article. A second logistic model calibrates the base decision score on validation data. Evaluate the locked model on test data only. This predicts a binary dataset label (CT annotation present vs absent). It is not a clinical outcome, disease severity or risk model; annotation absence is not a medical negative finding.

Report AUROC, AUPRC (compare with held-out prevalence), Brier score, log loss, accuracy and confusion matrix. Compare raw and calibrated probabilities without choosing a model using test results. Show an exact additive log-odds decomposition with training background reference, but explain that embedding dimensions have no direct clinical meaning.

## Phase 8 — Retrieval evaluation and model reliability
1. Paired test gallery: known image/caption pairs; evaluate image→caption and caption→image with Recall@1/5/10, MRR and nDCG@10. A random expected baseline is included.
2. Test query to train gallery: compare text-only, image-only, TF-IDF-only, and multimodal RRF using shared manual concept labels as a coarse binary relevance proxy. Report precision, recall, nDCG and the paired article-cluster bootstrap interval for multimodal minus text-only nDCG.
3. Answer quality: create 20–50 human-authored research queries before judging model outputs. Record evidence IDs, supported/unsupported claims and whether the system appropriately abstains. Compare same queries across configurations; have independent raters where possible.
4. Reliability: low maximum image-to-training cosine relative to the fifth percentile of validation similarities is an exploratory flag. A real OOD study would require independently defined shift cohorts and report OOD AUROC, AUPRC, FPR95 and selective risk; no OOD performance is claimed here.
5. Inspect article-group leakage, near duplicates, concept imbalance, figure-caption truncation, and possible pretrained model exposure to these sources.

## Phase 9 — Streamlit
For a local environment, install requirements and build:
```bash
python -m src.prepare --n 600
streamlit run app.py
```
Open http://localhost:8501. Select text-only, image-only or text+image. Select an optional UMLS concept, retrieve evidence, inspect matching source figures and attribution, and inspect computed modality probabilities for held-out figures. Use image-only mode to demonstrate retrieval without a live embedding model for the query. Free-form text requires CPU/GPU model loading.

## Phase 10 — GitHub
1. Open https://github.com/new.
2. Repository name: multimodal-clinical-rag-system.
3. Description: Research-focused multimodal radiology RAG using BiomedCLIP, Qdrant, SQLite, LangGraph and calibrated statistical learning.
4. Choose Public only for source code you are permitted to publish. Uncheck Add README (already included). Do not generate a new .gitignore (already included). Choose a code license after confirming dependencies and data terms; a code license cannot relicense dataset contents.
5. Unzip archive on your computer, open repository folder, and run:

```bash
git init
git add README.md IMPLEMENTATION_GUIDE.md Multimodal_Clinical_RAG.ipynb requirements.txt app.py Dockerfile .dockerignore .gitignore .env.example src tests .github
git status
git commit -m "Build multimodal radiology research RAG pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/multimodal-clinical-rag-system.git
git push -u origin main
```

Review git status before pushing. Do not upload data/, artifacts/, reports/ containing per-example content, secret keys or credentialed patient data. The CI workflow runs offline tests after push. Do not claim metrics until Colab ran successfully. The repository is not created automatically by this package.

For a one-click notebook launch, add:
```markdown
[Open in Colab](https://colab.research.google.com/github/YOUR_USERNAME/multimodal-clinical-rag-system/blob/main/Multimodal_Clinical_RAG.ipynb)
```
Replace YOUR_USERNAME in the URL; in the notebook's setup cell supply the GitHub clone URL. Colab changes do not automatically sync to GitHub; save a copy to GitHub from Colab or commit and push deliberate changes.

## Phase 11 — Deploy
Recommended: build Docker locally and mount the prepared private data and artifacts directories. See README commands. On an authorized VM, install Docker, clone the code repo, provision the assets privately (or run the preparation pipeline there), then start the container. Add HTTPS, authentication, backups and resource limits before sharing. Public demo deployment needs an authorized, carefully attributed subset and appropriate rights; do not make a private clinical collection accessible.

Streamlit Community Cloud: at https://share.streamlit.io/ choose Create app; select GitHub repo, main branch, app.py, and optional Advanced settings secrets. This route is conditional on arranging an authorized asset provisioning method and sufficient memory/storage; the code-only repo by design will display a missing-artifacts notice otherwise. Docker on a VM is the more reliable route for this particular model/data size.

## Phase 12 — Portfolio evidence
Add screenshots that do not disclose restricted data; share aggregate evaluation metrics after checking rights. Record sample size, data version, split strategy, model version, latency and limitations. Link a live authorized demo only when verified. In the README replace placeholder performance descriptions with actual findings, not fabricated values.

**Resume bullet after you complete the experiment:** Designed and implemented an evidence-grounded multimodal radiology research assistant integrating medical images, scientific captions, structured UMLS annotations and article-level provenance via BiomedCLIP, Qdrant, SQLite and LangGraph; evaluated retrieval and calibrated image-based annotation classification and packaged the interface for containerized deployment.

## Advanced clinical version
To fulfill the original patient-level decision-support vision, obtain individual MIMIC-IV and MIMIC-CXR credentialing and approvals. In a compliant environment, match subject/study and hospitalization identifiers, explicitly define an index time and outcome (e.g., fixed-horizon readmission), ensure all predictors precede the outcome, use subject-grouped temporal splits, fit and calibrate models, assess biases, test distribution shifts and validate clinical use with qualified reviewers. No patient-risk implementation or validation is claimed for ROCOv2. Use current PhysioNet policies for any online or LLM services.
