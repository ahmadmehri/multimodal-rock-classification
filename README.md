# Rock Image Classification with Multimodal Retrieval-Augmented Generation LLM+CNN+Color

**A MATLAB desktop system that identifies rock and mineral hand specimens from photographs by fusing CNN visual retrieval, colour analysis, and vision-LLM reasoning — running fully locally through [Ollama](https://ollama.com), or in the cloud.**

![Main interface](screenshots/00_main_gui.jpg)

Instead of training a fixed classifier, the system maintains a labelled **reference database** of specimen images and identifies a query by retrieving its most similar reference specimens and reasoning over them with a multimodal large language model (LLM). The class inventory is therefore **open-ended**: adding a new rock type is simply a matter of adding labelled images — no retraining, no GPU, no training corpus.

---

## Highlights

- **Dual-stream retrieval** — a visual stream (CNN features + spatially resolved HSV colour histogram) and a semantic stream (text-embedding similarity over LLM-generated specimen descriptions), fused by Reciprocal Rank Fusion (RRF).
- **Label-anonymised LLM adjudication** — the decision LLM sees the retrieved candidates' images and descriptions but **not their labels**, forcing it to reason from evidence rather than copy the top retrieval result.
- **Evidence-based confidence with abstention** — reported certainty is computed from retrieval similarity and inter-class margin, not from the LLM's unreliable self-rated probability, and an explicit *uncertain* flag is raised when the evidence is weak or the streams disagree.
- **Deterministic offline text embedding** — a built-in, domain-aware embedding (controlled geological vocabulary + hashed n-grams) that needs no model download and eliminates the embedding-model-mismatch failure mode by construction. External Ollama embedding models (e.g. `nomic-embed-text`) are also supported, guarded by a self-consistency probe.
- **Multi-CNN ensemble mode** — ResNet-50/18, VGG-16/19, and GoogLeNet backbones can index the same database and be fused at query time.
- **Robust image ingestion** — a multi-tier decoder (native `imread` → bundled `dwebp.exe` → Python/Pillow → Windows WIC) handles WebP/AVIF/HEIC with zero user setup.
- **Built-in evaluation harness** — runs the *exact* interactive classification code path over a labelled test folder and reports Top-K accuracy with bootstrap confidence intervals, balanced accuracy, Cohen's κ, MCC, per-class P/R/F1, confusion matrices (rock-type and geological-category level), MAP/MRR/NDCG retrieval metrics, ROC-AUC similarity analysis, and a RAG decomposition that separates retrieval quality from LLM decision quality.
- **Knowledge-augmented chat** — a RAG chat assistant over uploaded documents (.txt/.pdf/.docx) that can also ground classification decisions in geological literature.
- **Local or cloud** — point it at a local Ollama server (fully offline, private) or at Ollama Cloud with an API key.
- **Works without an LLM at all** — Pure CNN mode and the full database manager run with plain MATLAB alone; Ollama is needed only for the LLM-assisted modes and the chat assistant.

---

## How it works

```mermaid
flowchart LR
    A[Query photo] --> B[Robust multi-tier decode]
    B --> C[CNN features<br/>ResNet / VGG / GoogLeNet]
    B --> D[HSV colour histogram<br/>global + 2x2 spatial]
    B --> E[Vision-LLM description<br/>controlled vocabulary]
    C --> F[Blended visual vector]
    D --> F
    E --> G[Deterministic text embedding]
    F --> H[Visual nearest-neighbour retrieval]
    G --> I[Semantic retrieval]
    H --> J[Reciprocal Rank Fusion]
    I --> J
    J --> K[LLM decision over<br/>label-anonymised candidates]
    K --> L[Final label +<br/>evidence-based confidence]
```

A query image passes through up to six stages:

1. **Robust decoding** — format detected from content; WebP via the bundled Google decoder; transparent pixels flattened against the ImageNet mean colour (not white) to avoid spurious CNN activations.
2. **Visual encoding** — an L2-normalised CNN feature vector blended with a 3,840-bin HSV colour descriptor under a tunable colour weight *w* (default 0.30). Both parts are stored separately per specimen, so changing *w* re-indexes the database in seconds without re-processing images.
3. **Visual retrieval** — exhaustive nearest-neighbour search; cosine similarity recovered exactly from Euclidean distance on unit vectors.
4. **Semantic encoding (optional)** — the query is verbalised by a vision LLM with a strict observation-only prompt (no rock-type names allowed; leaked names are stripped before embedding), then embedded into the same space as the stored descriptions.
5. **Rank fusion** — visual and semantic rankings merged by RRF (`w / (rank + 60)`), with a quality gate (*Sem Min*) for candidates found only by the text stream.
6. **LLM decision** — a structured, ordered-elimination prompt over the fused, name-hidden candidates returns the label, the reasoning, and a stream-agreement signal; confidence is then derived from the retrieval evidence.

### Classification modes

| Mode | Pipeline | LLM calls | Speed |
|---|---|---|---|
| **Pure CNN** | Top-1 of blended visual retrieval | none | fastest |
| **Visual Only** | Visual top-K → LLM adjudication | decision | medium |
| **Dual-Stream** | Visual + semantic, RRF-fused → LLM | description + decision | slowest |
| **Pure LLM** | Semantic-only retrieval → LLM | description + decision | slowest |

---

## Screenshots

**Classifying a specimen** — the query (left) with its retrieved nearest reference specimens, per-candidate cosine similarities, and the final decision:

![Classification example](screenshots/01_classification_example.jpg)

**Retrieval over a confusable lithology** — a banded marble query retrieving marble, gneiss, and granodiorite candidates; the dashed box marks the candidate set passed to the decision LLM:

![Retrieval candidates](screenshots/02_retrieval_candidates.jpg)

**Live evaluation run** — the harness shows each test sample, its retrieved candidates, the LLM decision, and the running count; runs are cancellable:

![Evaluation in progress](screenshots/03_evaluation_live.jpg)

**Evaluation outputs** — confusion matrices at the geological-category level (igneous / metamorphic / sedimentary) and at the rock-type level, exported automatically together with the full metric workbook:

| Geological category (tier-2) | Rock type |
|---|---|
| ![Tier-2 confusion matrix](screenshots/04_confusion_tier2.png) | ![Rock-type confusion matrix](screenshots/05_confusion_rock_types.png) |

---

## Requirements

| Component | Requirement |
|---|---|
| MATLAB | R2022b or later |
| Toolboxes | Deep Learning Toolbox, Image Processing Toolbox, Statistics and Machine Learning Toolbox |
| CNN backbones | The Deep Learning Toolbox *Model* support package for each backbone you enable (e.g. *Deep Learning Toolbox Model for ResNet-50 Network*) |
| Ollama | *Required for LLM modes and chat only* — a local [Ollama](https://ollama.com) install (default `http://localhost:11434`) or an Ollama Cloud API key. **Pure CNN classification and database management work without Ollama** |
| Vision model | Any vision-capable Ollama model, e.g. `llava`, `qwen3-vl`, `llama3.2-vision`, `minicpm-v` |
| Embedding model | *Optional* — the built-in deterministic embedding works offline with no download; `nomic-embed-text` or similar can be used instead |
| OS | Windows for the zero-setup WebP path and standalone packaging; other platforms fall back to the Python/Pillow decode tier |

---

## Getting started

1. **Clone the repository** and open the folder in MATLAB.

2. **Install Ollama and pull a vision model** *(skip this step entirely if you only need Pure CNN mode — the app runs without Ollama)*:

   ```
   ollama pull llava            # or qwen3-vl, llama3.2-vision, ...
   ollama pull nomic-embed-text # optional - built-in embedding is the default
   ```

3. **Launch the app:**

   ```matlab
   LocalOllamaRAGChat_RockClassification
   ```

   The app connects to the local Ollama server, detects the installed models, and automatically selects the best vision-capable model (with self-healing fallback if a previously preferred model has been removed).

4. **Build a reference database** — open **Manage Database**:
   - *Add Samples* — add specimens one at a time with an image, a rock-type label, and your own geological notes (your notes become the specimen's semantic description).
   - *Batch import* — import a labelled folder tree; a vision LLM writes the descriptions automatically.
   - *Build/Rebuild Search Index* — computes CNN features, colour histograms, and text embeddings.
   - *Save Database to File* — persists everything to a single `.mat` for reuse and sharing.

5. **Classify** — select an image (an interactive crop tool isolates the specimen from the background), choose a mode, and press **Classification**.

### Key tunable parameters

| Parameter | Default | Meaning |
|---|---|---|
| Colour Weight (*w*) | 0.30 | Colour vs CNN blend in the visual descriptor (0 = pure CNN, 1 = pure colour) |
| Dual-Stream Balance | 0.50 | Visual vs semantic stream weight in RRF fusion |
| Sem Min | 0.70 | Minimum text similarity for a candidate found *only* by the semantic stream to be admitted |
| Similar Samples (K) | 3 | Retrieval neighbourhood size |
| Min Similarity | 0.50 | CNN similarity gate below which a match is reported as weak |
| LLM Candidates | 3 | Number of fused candidates presented to the decision LLM |

All sampling parameters of the LLMs (temperature, top-p/k, seed, context length, penalties, Mirostat, …) are adjustable in **Settings**.

---

## Evaluation harness

The evaluation tab (enabled via *Settings → Research*) benchmarks an enrolled database against a held-out, labelled test folder using **the same engine as interactive classification** — measured accuracy reflects real behaviour, not an optimistic surrogate.

Accepted dataset layouts:

```
flat:          root / <rock-type> / *.jpg
hierarchical:  root / <main-class> / <rock-type> / <sub-class> / *.jpg
```

Each run exports a timestamped folder with a multi-sheet Excel workbook (summary, RAG pipeline decomposition, per-class metrics, both confusion matrices, retrieval metrics, similarity distributions, per-sample log, error log), a `.mat` archive with JSON summary, and the parameter file that makes the run reproducible. A dedicated **Sem Min sweep** re-runs the full evaluation across a list of semantic-threshold values and plots Top-1 accuracy against the threshold.

---

## Repository structure

```
├── LocalOllamaRAGChat_RockClassification.m   # main application (GUI, chat, settings, database manager, evaluation)
├── RockClassificationModule.m                # classification engine: features, retrieval, fusion, LLM decision, confidence
├── RockEvaluationModule.m                    # benchmarking harness and metrics
├── fmTextEmbed.m                             # built-in deterministic geological text embedding
├── fmReadImage.m                             # robust multi-tier image decoder
├── fmApplyTheme.m                            # UI theming
├── openLLMHelpWindow.m                       # in-application help guide
├── bin/
│   ├── dwebp.exe                             # Google's official WebP decoder (BSD-licensed), enables offline WebP
│   └── README.txt                            # provenance and packaging notes for the binary
├── docs/                                     # standalone HTML help (servable via GitHub Pages)
└── screenshots/                              # images used in this README
```

Reference databases (`.mat`) are deliberately excluded from version control — they are large data artefacts. Share them via GitHub Releases, Git LFS, or external hosting and link them here.

---

## Documentation

- The **in-application help** (the `? Help` button) covers every control, mode, and parameter.
- The same guide is available as a standalone site in [`docs/`](docs/) — enable **GitHub Pages** (Settings → Pages → deploy from `docs/`) to publish it.
- A detailed technical report describing the architecture, algorithms, and exact production constants is available from the author and will be linked here upon publication.

## Citation

If you use this system in academic work, please cite:

> Mehri, A. *A Multimodal Retrieval-Augmented System for Rock and Mineral Image Classification: Architecture, Algorithms, and Evaluation of a CNN–Colour–Semantic Dual-Stream Pipeline with Local and Cloud Large Language Models.* Technical Report, Rock Mechanics Laboratory, 2026.

A BibTeX entry will be added when the report is published.

## License

A license has not yet been assigned. Until one is added, all rights are reserved — please contact the author for reuse or collaboration.

## Contact

**Ahmad Mehri** — Rock Mechanics Laboratory
📧 rockmec.lab@gmail.com

Issues and suggestions are welcome via the GitHub issue tracker.
