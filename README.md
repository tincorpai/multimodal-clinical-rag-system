# Radiology Evidence Explorer: Multimodal Clinical RAG

**Author:** Dr. Taiwo Adetunji Famuyiwa  
**Status:** Research portfolio starter implementation; results must be generated and verified by running the notebook.

## Problem

Can aligned biomedical text and image embeddings, structured concept metadata and hybrid retrieval help researchers locate and summarize pertinent radiology literature figures with traceable evidence?

This project uses **ROCOv2** (real medical figures, corresponding article captions, manually curated UMLS concept annotations and article attribution). It is a research literature assistant, not a clinical decision support device. It does not contain EHR encounters, vital signs, laboratory measurements or patient outcomes. Accordingly, its statistical model predicts the dataset's *CT modality annotation*, not mortality, disease, admission or readmission.

## Architecture

```mermaid
flowchart TD
    A[ROCOv2 images] --> B[BiomedCLIP image encoder]
    C[Article captions] --> D[BiomedCLIP text encoder]
    E[Manual UMLS concepts and article provenance] --> F[SQLite]
    B --> G[Qdrant named image vectors]
    D --> H[Qdrant named text vectors]
    C --> I[TF-IDF lexical search]
    G --> J[Reciprocal rank fusion]
    H --> J
    I --> J
    F -->|Parameterized filters and counts| J
    Q[Research question and/or selected image] --> R[LangGraph retrieve]
    R --> J
    J --> K[Evidence records with source IDs]
    K --> L[LangGraph generate or extract]
    L --> M[Citation-ID validation]
    M --> N[Streamlit research interface]
    B --> O[Calibrated logistic modality classifier]
    O --> N
```

**Why two vector names?** BiomedCLIP aligns text and images into one embedding space, so cross-modal cosine comparison is meaningful. Named Qdrant vectors preserve which representation was used; TF-IDF contributes lexical relevance and SQLite handles exact CUI filtering and counts. RRF combines ranks rather than incomparable raw scores.

## Data and licenses

- Original record (version 2.0.1): https://doi.org/10.5281/zenodo.10821435
- Data paper: Rückert et al. (2024), *Scientific Data*, 11, 688. https://doi.org/10.1038/s41597-024-03496-6
- Model: https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- Source files: `valid_images.zip` (~860 MB), `valid_captions.csv`, `valid_concepts_manual.csv`, `cui_mapping.csv`, `license_information.csv`.
- All files are downloaded from the official Zenodo record and checked against published MD5s. The sample manifest joins on image ID and retains the original PMCID, source article link and attribution. It uses a custom article-grouped 60/20/20 split within the original **valid** partition for a small project; it is not an official benchmark or full-dataset evaluation.
- This project does not redistribute source images, captions, concept files, generated embeddings, or model artifacts in Git. Review the applicable dataset and per-image terms, including NC restrictions where relevant, before sharing, hosting, or transmitting them. Preserve the attribution for every displayed figure and disclose image preprocessing. If public display is not authorized, deploy a private, access-controlled instance or a separately reviewed licensed demo subset. Original captions are literature descriptions, not patient chart notes or diagnostic reports.

## Quick start: Google Colab

1. Download/unzip this repository or upload the provided repository ZIP to Colab.
2. Open `Multimodal_Clinical_RAG.ipynb` at **https://colab.research.google.com/**.
3. Select Runtime → Change runtime type → GPU (recommended).
4. Run the notebook cells in order. It installs dependencies, prepares 600 examples, embeds text/images, creates Qdrant and SQLite indexes, executes a LangGraph workflow, evaluates retrieval, and fits a modality model.
5. The full source modules are included; no missing local helper modules need to be created.

For a local machine, use Python 3.11:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.prepare --n 600
python -m unittest discover -s tests -v
streamlit run app.py
```

Data/model downloads require internet and disk space. The neural model is large; CPU runs more slowly. The dependency ranges are a starter compatibility specification, not a fully validated lockfile. Save the exact environment after a successful Colab run.

## Repository map

```text
multimodal-clinical-rag-system/
  Multimodal_Clinical_RAG.ipynb
  README.md
  IMPLEMENTATION_GUIDE.md
  app.py
  requirements.txt
  Dockerfile
  .dockerignore
  .gitignore
  .env.example
  .github/workflows/ci.yml
  src/
    data.py          acquisition, schema, metadata and article grouping
    embeddings.py    aligned BiomedCLIP embedding extraction
    retrieval.py     Qdrant, TF-IDF, SQLite and rank fusion
    workflow.py      LangGraph evidence retrieval and generation
    modeling.py      calibrated statistical classifier, additive explanations
    evaluate.py      paired retrieval metrics and ablation comparison
    prepare.py       one-command pipeline
  tests/test_core.py
```

Generated directories (ignored by Git): `data/`, `artifacts/`, `reports/`.

## Research evaluation

| Component | Evaluation |
|---|---|
| Paired cross-modal retrieval | Recall@1/5/10, MRR, nDCG@10, random expected baseline; article-cluster bootstrap CI |
| Held-out query → training corpus | Text-only, image-only, lexical-only and multimodal RRF; binary relevance proxy = shared manual concept; precision@5, recall@5, nDCG@5 |
| Paired ablation | Mean difference in nDCG@5, article-cluster bootstrap 95% CI |
| Image-only statistical model | Logistic regression on frozen image embeddings, article-disjoint calibration; AUROC, AUPRC, Brier, log loss, accuracy, confusion matrix |
| Explainability | Exact additive calibrated log-odds contributions with training-mean embedding baseline (linear interventional SHAP); embedding dimensions are not clinical predictors |
| Low-similarity screening | Validation-derived 5th percentile of maximum image-to-train cosine similarity; exploratory flag, not validated OOD detection |
| Answer evaluation | Citation ID membership, source traceability, human evidence entailment and unsupported-claim review |

Run `python -m src.prepare --n 600` to generate metrics; this repository does **not** claim measured performance before execution. The test gallery for paired retrieval contains known image/caption pairs; the app's retrieval corpus includes only training images. The separate ablation tests held-out queries against the training corpus. Shared UMLS concept relevance is a coarse proxy, not clinical ground truth. Pretraining overlap with ROCOv2 source literature is possible.

## Optional LLM generation

The app works without an API key in evidence-retrieval mode. For grounded generation, set `OPENAI_API_KEY` and `OPENAI_MODEL` to a Responses API model available in your account. Use a local environment or Streamlit secrets, never commit keys. Only enable API generation after reviewing data terms and confirming that the supplied query and retrieved captions may be sent externally. Do not enter PHI or restricted data. Citation-ID validation does not prove every claim is entailed; human review remains necessary.

```toml
# .streamlit/secrets.toml (local, ignored by Git)
OPENAI_API_KEY = "YOUR_KEY"
OPENAI_MODEL = "YOUR_AVAILABLE_MODEL"
```

## Deployment

The recommended path is a Dockerized Streamlit instance with mounted, locally prepared data and artifacts.

```bash
docker build -t radiology-rag .
docker run --rm -p 8501:8501 \
  -v "${PWD}/data:/app/data:ro" \
  -v "${PWD}/artifacts:/app/artifacts:ro" \
  -v "${PWD}/reports:/app/reports:ro" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  radiology-rag
```

Prepare assets first (the Colab notebook also shows how to export them privately). On a cloud VM use sufficient CPU/RAM/disk (start with 4 vCPU/8–16 GB RAM, depending on your model and sample), HTTPS and access control. Never expose a raw service containing restricted data. Keep secrets in your host's secret manager. Optional generation uses metered API access; consider authentication and rate limits.

Streamlit Community Cloud can deploy GitHub apps, but the pretrained encoder and large dataset may exceed free hosted resources; this repo intentionally does not commit data. The app requires the precomputed assets to be provisioned on its host. Do not expect a code-only GitHub repo to produce a ready-to-use Community Cloud demo without an authorized artifact provisioning step. For a public recruiter demo, curate a rights-cleared nonclinical research subset, preserve attribution, then host the Docker container or provision those assets on an appropriate host. Image-only retrieval uses saved query vectors; free-form text needs the model.

## Responsible scope and next research phase

To implement true patient-level clinical decision support, obtain authorized MIMIC-IV/MIMIC-CXR access and a compliant environment. Link only matched patient/study identifiers, specify prediction index time, exclude post-index outcomes, split by subject and time, and define validated outcomes. Add structured EHR variables and calibrated models, external validation, fairness, clinical risk review, reliability monitoring, and human oversight. Check current PhysioNet access and LLM-use terms before using any cloud services. Never put MIMIC data or derived vectors into this public repository.

## Resume bullet (use after implementation/verification)

Designed a research-focused multimodal RAG system integrating radiological images, biomedical captions, structured UMLS concepts and article provenance using BiomedCLIP, Qdrant, SQLite, hybrid retrieval and LangGraph orchestration; developed grouped retrieval evaluation, calibrated image-embedding classification, citation checks, and a Dockerized Streamlit interface.

Replace this with actual measured metrics only after a successful experiment. Avoid claiming clinical validation, patient risk prediction or a live deployment that has not occurred.
