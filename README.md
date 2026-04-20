# Burrows' Delta — Stylometric Analysis of Shakespeare Sonnet Translations

A Python pipeline for stylometric analysis of Czech **human translations (HT)** and **machine translations (MT)** of Shakespeare's sonnets, using Burrows' Delta as the distance measure.

---

## Theoretical Background

This pipeline is inspired by and methodologically grounded in:

> Mikros, G., Sosoni, V., Manousakis, V., & Polychroniou, K. (2026). Burrows' Delta as a Convergent Validator: Stylometric Analysis for Complementary Machine Translation Evaluation. *Journal of Quantitative Linguistics*. https://doi.org/10.1080/09296174.2026.2612931

The article is included in this repository as [`Burrows Delta as a Convergent Validator...pdf`](./Burrows%20%20Delta%20as%20a%20Convergent%20Validator%20%20Stylometric%20Analysis%20for%20Complementary%20Machine%20Translation%20Evaluation.pdf) under its original **Open Access CC BY 4.0** licence.

Burrows' Delta measures stylistic distance between texts by:
1. Identifying the *N* Most Frequent Words (MFW) across the entire corpus — referred to as **stopwords** in the stylometric sense, i.e. function words that carry the strongest authorship/style signal.
2. Computing **relative frequencies** of those MFW for each text.
3. Normalising frequencies to **Z-scores** so that all words contribute on equal scale.
4. Calculating pairwise **Manhattan distance** over Z-score vectors: Δ(A, B) = (1/N) Σ |z(A,w) − z(B,w)|

A lower Delta indicates greater stylistic similarity.

---

## Corpus

The corpus consists of **Sonnets 1–10** in Czech translation, organised by translator or MT system:

| Folder | Group tag | Type |
|--------|-----------|------|
| `sonety_JV/` | `JV` | Human translation |
| `Václav Z. J. Pinkava/` | `VZJP` | Human translation |
| `Strojove preklady Sonety/` | `GPT` / `DeepL` / `Google` | Machine translation |

The original Shakespeare texts (`sonety_WS/`) are **excluded from the analysis** by default — comparing Czech translations against their English source via Delta would conflate language distance with stylistic distance, masking the HT vs. MT signal.

---

## Project Structure

```
.
├── data/                        # Source .txt files (one subfolder per translator/system)
├── src/
│   └── stylometry.py            # Core pipeline (loading, MFW, Z-scores, Delta, plots)
├── output/                      # Generated on first run
│   ├── mfw_stopwords.csv        # Ranked MFW list used as features
│   ├── delta_matrix.csv         # Full pairwise Burrows' Delta matrix
│   ├── dendrogram.png           # Hierarchical clustering dendrogram
│   ├── mds.png                  # 2D MDS projection of Delta distances
│   ├── pca.png                  # PCA of Z-score vectors with word-loading arrows
│   └── heatmap.png              # Annotated Delta distance heatmap
├── main.py                      # Entry point
├── requirements.txt
├── pyrightconfig.json
└── .vscode/launch.json          # VSCode debugger configuration
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows PowerShell
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Run with defaults (MFW = 100, Ward linkage)
python main.py

# Use top 200 most frequent words
python main.py --mfw 200

# Change hierarchical clustering method
python main.py --linkage complete

# Disable word-loading arrows on PCA plot
python main.py --no-biplot
```

Alternatively, use the pre-configured **VSCode debugger** (`Ctrl+Shift+D` → *Run Burrows Delta (defaults)* → `F5`).

---

## Output Description

| File | Description |
|------|-------------|
| `mfw_stopwords.csv` | The *N* most frequent words (stopwords) used as stylometric features, ranked by corpus frequency |
| `delta_matrix.csv` | Symmetric N×N matrix of pairwise Burrows' Delta values |
| `dendrogram.png` | Hierarchical clustering tree; texts joined at lower height are more similar |
| `mds.png` | Classical MDS (PCoA) — 2D projection that preserves Delta distances; the standard visualisation in stylometry |
| `pca.png` | PCA of raw Z-score feature vectors with biplot arrows indicating which function words drive the separation |
| `heatmap.png` | Colour-coded Delta matrix with clustering on both axes; shows exact numeric distances at a glance |

Each plot colours texts by translator/system prefix (`JV`, `VZJP`, `GPT`, `DeepL`, `Google`) for immediate visual grouping.

---

## Dependencies

```
numpy
pandas
matplotlib
scipy
seaborn
```

No external NLP libraries are required. The tokeniser is Unicode-aware and handles Czech diacritics (á, č, ě, š, ž, ř, …) natively.

---

## Licence

Code: [MIT](https://opensource.org/licenses/MIT)

The included article PDF is reproduced under its original **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence:
© 2026 The Author(s). Published by Informa UK Limited, trading as Taylor & Francis Group.
