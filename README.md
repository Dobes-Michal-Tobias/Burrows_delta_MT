# Burrows' Delta — Stylometric Analysis of Shakespeare Sonnet Translations

A Python pipeline for stylometric analysis of Czech **human translations (HT)** and **machine translations (MT)** of Shakespeare's sonnets, using Burrows' Delta as the core distance measure.

---

## Theoretical Background

This pipeline is inspired by and methodologically grounded in:

> Mikros, G., Sosoni, V., Manousakis, V., & Polychroniou, K. (2026). Burrows' Delta as a Convergent Validator: Stylometric Analysis for Complementary Machine Translation Evaluation. *Journal of Quantitative Linguistics*. https://doi.org/10.1080/09296174.2026.2612931

The article is included in this repository as [`Burrows Delta as a Convergent Validator...pdf`](./Burrows%20%20Delta%20as%20a%20Convergent%20Validator%20%20Stylometric%20Analysis%20for%20Complementary%20Machine%20Translation%20Evaluation.pdf) under its original **Open Access CC BY 4.0** licence.

**Burrows' Delta** is a measure of stylistic distance widely used in authorship attribution and translation studies. The central insight is that authors and translators unconsciously reproduce characteristic patterns in how they use the most common words of a language — particularly function words such as prepositions, conjunctions, and particles. These patterns are stable, largely involuntary, and therefore discriminative. A lower Delta value between two texts means they are *more* stylistically similar.

---

## Corpus Design

The corpus was compiled collaboratively by students of the seminar **Current Approaches to Grammar Theory**, led by doc. Mgr. Dan Faltýnek, Ph.D. (Department of General Linguistics, Palacký University Olomouc).

It consists of Czech translations of **Sonnets 1–10**, organised by translator or MT system:

| Folder | Group tag | Type |
|--------|-----------|------|
| `sonety_JV/` | `JV` | Human translation |
| `Václav Z. J. Pinkava/` | `VZJP` | Human translation |
| `Strojove preklady Sonety/` | `GPT` / `DeepL` / `Google` | Machine translation |

**Why are the original Shakespeare texts excluded?**
The `sonety_WS/` folder (original English) is excluded from the analysis by default. Including it would conflate *language distance* (English vs. Czech) with *stylistic distance* between translators — the English originals would trivially dominate the Delta space and mask the HT vs. MT signal we are investigating. The analysis is intentionally restricted to Czech-language texts only.

---

## Pipeline — Step by Step

The full pipeline is implemented in [`src/stylometry.py`](src/stylometry.py) and orchestrated by [`main.py`](main.py).

### Step 1 — Text Loading (`load_texts`)

The loader walks all subdirectories under `data/` recursively and reads every `.txt` file (UTF-8). Because the original filenames follow inconsistent naming conventions across folders (`sonet 1_JV.txt`, `Sonnet 1_strojovy preklad GPT.txt`, `sonnet_1 google translate.txt`), labels are derived algorithmically:

- The **group tag** (`JV`, `VZJP`, `GPT`, `DeepL`, `Google`) is resolved from the folder name via a lookup table; for the machine translation folder, it falls back to keyword detection in the filename.
- The **sonnet number** is extracted by finding the first integer in the filename with a regular expression and zero-padding it to two digits.

The result is a consistent label space: `JV_s01`, `VZJP_s03`, `GPT_s07`, `DeepL_s10`, etc.

### Step 2 — Tokenisation (`tokenize`)

Each text is lowercased, typographic quotation marks and apostrophes are normalised, and all non-word characters (punctuation, numbers) are removed. The tokeniser uses Python's Unicode-aware `\w` class, so **Czech diacritics** (á, č, ě, š, ž, ř, …) are preserved without transliteration — `být` and `byt` remain distinct tokens.

English contractions (`don't`, `'tis`) are collapsed to a single token by stripping the apostrophe.

### Step 3 — Most Frequent Words / MFW (`get_mfw`)

The *N* most frequent words are identified by aggregating token counts across the **entire corpus**. The default is N = 100; it can be changed via `--mfw`.

These words constitute the **feature space** — referred to in stylometric tradition as *stopwords*, not because they are removed, but precisely because they are *kept* as the primary signal. This is a shared vocabulary: every text is subsequently represented by the same N dimensions, even if a given word never appears in it (frequency = 0).

The MFW list is saved to `output/mfw_stopwords.csv` for inspection.

### Step 4 — Relative Frequency Matrix (`build_frequency_matrix`)

For each text and each MFW, the pipeline computes the **relative frequency**:

```
freq(text, word) = count(word in text) / total_words(text)
```

Using relative rather than raw frequencies normalises for text length, making texts of different sizes (individual sonnets vs. larger units) directly comparable. The result is a matrix of shape *(num_texts × N)*.

### Step 5 — Z-Score Normalisation (`compute_zscores`)

Raw relative frequencies are transformed into **Z-scores** for each word across the corpus:

```
z(text, w) = ( freq(text, w) − μ_w ) / σ_w
```

where μ_w and σ_w are the corpus-wide mean and standard deviation for word *w* (sample std, ddof = 1).

Z-scoring serves two purposes:
1. It removes the absolute frequency bias — a very common word does not dominate a rare one simply by occurring more often.
2. It makes the contribution of every word commensurable regardless of its base rate in the language.

Words with zero variance (identical frequency in every text) are set to 0 — they carry no discriminating information.

### Step 6 — Burrows' Delta (`burrows_delta`)

Pairwise stylistic distance is computed for all text pairs as the **mean absolute difference of Z-score vectors** — equivalent to the Manhattan (L1) distance scaled by N:

```
Δ(A, B) = (1/N) · Σ_w | z(A, w) − z(B, w) |
```

The result is a symmetric *num_texts × num_texts* distance matrix saved to `output/delta_matrix.csv`. Lower values indicate greater stylistic proximity.

---

## Visualisations

All plots colour each data point by its group tag (`JV`, `VZJP`, `GPT`, `DeepL`, `Google`) for immediate visual grouping.

### Dendrogram (`output/dendrogram.png`)

Hierarchical agglomerative clustering is applied to the condensed Delta distance matrix using Ward linkage (default) or an alternative method (`--linkage complete|average|single`). The result is a **dendrogram** whose branch heights directly correspond to Burrows' Delta: texts joined at a lower height are more stylistically similar.

Ward linkage minimises within-cluster variance and typically produces the cleanest partitions. If branch lengths appear distorted, switching to `complete` linkage is recommended, as it makes fewer assumptions about the geometry of the distance space.

### MDS — Multidimensional Scaling (`output/mds.png`)

Classical MDS (also known as Principal Coordinate Analysis, PCoA) projects the pairwise Delta matrix into two dimensions while preserving inter-text distances as faithfully as possible. This is the **standard visualisation in stylometry** because it uses the precomputed Delta values directly — spatial distances in the plot reflect Burrows' Delta.

The algorithm double-centres the squared distance matrix and eigendecomposes it; the two axes correspond to the top eigenvectors scaled by √eigenvalue. The percentage of variance explained by each axis is shown on the axis labels and printed to the console.

No external dependencies (e.g. scikit-learn) are required; the implementation uses NumPy only.

### PCA — Principal Component Analysis (`output/pca.png`)

PCA is computed via SVD on the Z-score feature matrix (not the distance matrix). It is a **complementary view to MDS**: while MDS shows *how far apart* the texts are, PCA additionally reveals *which words* drive the separation via a **biplot** — grey arrows pointing in the direction each word pulls the texts.

This is particularly useful for seminar discussion: one can point to a cluster and say "these texts are grouped here because they systematically overuse word X relative to the corpus mean."

The top 10 words by combined PC1+PC2 loading magnitude are drawn as arrows (disable with `--no-biplot`).

### Heatmap (`output/heatmap.png`)

The full pairwise Delta matrix is rendered as an annotated **clustermap** (seaborn). The colour gradient encodes distance (yellow = close, red = distant); row and column ordering follows hierarchical clustering, mirroring the dendrogram. Numeric Delta values are annotated directly in each cell when the matrix is small enough (≤ 20 texts).

---

## Project Structure

```
.
├── data/                        # Source .txt files (one subfolder per translator/system)
├── src/
│   └── stylometry.py            # Core pipeline (loading, MFW, Z-scores, Delta, plots)
├── output/                      # Generated on first run
│   ├── mfw_stopwords.csv        # Ranked MFW list (stopwords) used as features
│   ├── delta_matrix.csv         # Full pairwise Burrows' Delta matrix
│   ├── dendrogram.png           # Hierarchical clustering dendrogram
│   ├── mds.png                  # 2D MDS projection of Delta distances
│   ├── pca.png                  # PCA of Z-score vectors with word-loading arrows
│   └── heatmap.png              # Annotated Delta distance heatmap
├── main.py                      # Entry point
├── requirements.txt
└── README.md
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

# Change hierarchical clustering linkage method
python main.py --linkage complete

# Disable word-loading arrows on the PCA biplot
python main.py --no-biplot
```

To update `requirements.txt` after installing new packages:
```bash
pip freeze > requirements.txt
```

---

## Dependencies

```
numpy, pandas, matplotlib, scipy, seaborn
```

No external NLP libraries are required. The tokeniser is Unicode-aware and handles Czech diacritics natively.

---

## Licence

Code: [MIT](https://opensource.org/licenses/MIT)

The included article PDF is reproduced under its original **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence:
© 2026 The Author(s). Published by Informa UK Limited, trading as Taylor & Francis Group.
