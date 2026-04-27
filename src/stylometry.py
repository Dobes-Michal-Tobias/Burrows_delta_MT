"""
Stylometric Analysis using Burrows' Delta
==========================================
Burrows' Delta is a measure of stylistic distance between texts, widely used
in authorship attribution and translation studies. The core idea:

  1. Build a shared vocabulary of the N Most Frequent Words (MFW) across all texts.
  2. Express each text as a vector of *relative frequencies* for those N words.
  3. Normalise using Z-scores so that common words do not dominate rare ones.
  4. Measure pairwise distance as the *Manhattan (city-block) distance* between
     Z-score vectors — the lower the Delta, the more stylistically similar two texts are.

DIRECTORY STRUCTURE
  data/ may contain .txt files directly or organised into one level of
  subdirectories (one folder per translator/system).  Labels are derived
  automatically: group tag comes from the folder name, sonnet number is
  extracted by regex from the filename.  Example output labels:
    WS_s01, JV_s01, VZJP_s01, GPT_s01, DeepL_s01, Google_s01
"""

import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend — safe for scripts without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform


# ---------------------------------------------------------------------------
# COLOUR PALETTE  (one colour per translator/system prefix)
# ---------------------------------------------------------------------------
# Seaborn's "tab10" gives 10 visually distinct colours.
_PALETTE = [plt.get_cmap("tab10")(i) for i in range(10)]  # list of 10 RGBA tuples


def _group_colours(labels: list[str]) -> tuple[list[str], dict[str, str]]:
    """
    Assign a colour to each label based on the prefix before the first '_'.
    Returns (colour_list, group→colour mapping) for legend construction.
    """
    groups = [lbl.split("_")[0] for lbl in labels]
    unique_groups = list(dict.fromkeys(groups))      # preserve insertion order
    group_to_colour = {
        g: "#{:02x}{:02x}{:02x}".format(
            int(_PALETTE[i % 10][0] * 255),
            int(_PALETTE[i % 10][1] * 255),
            int(_PALETTE[i % 10][2] * 255),
        )
        for i, g in enumerate(unique_groups)
    }
    colours = [group_to_colour[g] for g in groups]
    return colours, group_to_colour


# ---------------------------------------------------------------------------
# LABEL DERIVATION
# ---------------------------------------------------------------------------

# Maps lowercase folder name → short group tag used in plot labels.
# Files directly in data/ (no subfolder) fall back to filename-based parsing.
_FOLDER_TO_GROUP: dict[str, str | None] = {
    "sonety_ws":                    "WS",
    "sonety_jv":                    "JV",
    "václav z. j. pinkava":         "VZJP",
    "strojove preklady sonety":     None,   # group determined from filename
    "mt_sonety-novy":               None,   # mixed folder — group from filename
}

# Substrings searched (lowercase) inside the filename stem to determine group.
# Order matters: more specific patterns first.
_FILENAME_KEYWORDS: list[tuple[str, str]] = [
    ("google",  "Google"),
    ("gemini",  "Gemini"),
    ("deepl",   "DeepL"),
    ("gpt",     "GPT"),
    ("_vzjp",   "VZJP"),   # underscore prevents accidental matches
    ("_jv",     "JV"),
]


def _derive_label(folder_name: str | None, file_stem: str) -> str:
    """
    Build a clean, consistent label of the form  GROUP_sNN  (e.g. 'WS_s01').

    Resolution order:
      1. If folder_name matches a known entry in _FOLDER_TO_GROUP with a
         non-None tag → use that tag as the group.
      2. Otherwise scan the filename for MT system keywords (Google/DeepL/GPT).
      3. Fallback: use the raw folder name (or 'unknown').

    The sonnet number is extracted by finding the first integer in the stem
    and zero-padding it to two digits so labels sort correctly.
    """
    stem_lower   = file_stem.lower()
    folder_lower = (folder_name or "").lower()

    # Determine group
    group: str | None = _FOLDER_TO_GROUP.get(folder_lower)
    if group is None:
        for keyword, tag in _FILENAME_KEYWORDS:
            if keyword in stem_lower:
                group = tag
                break
    if group is None:
        group = folder_name or "unknown"

    # Extract sonnet number (first run of digits in the filename)
    nums = re.findall(r"\d+", file_stem)
    sonnet_num = f"s{int(nums[0]):02d}" if nums else "s??"

    return f"{group}_{sonnet_num}"


# ---------------------------------------------------------------------------
# 1. TEXT LOADING
# ---------------------------------------------------------------------------

def load_texts(
    data_dir: str,
    exclude_groups: list[str] | None = None,
) -> dict[str, str]:
    """
    Recursively read every .txt file under *data_dir* and return a
    {label: raw_text} dict.  Labels have the form GROUP_sNN (e.g. 'JV_s03').

    exclude_groups — list of group tags whose files are silently skipped.
      Default: ["WS"] — the original Shakespeare texts are excluded because
      comparing Czech translations against their English source via Burrows'
      Delta conflates language distance with style distance, which would
      dominate and mask the HT vs. MT signal we actually care about.
    """
    if exclude_groups is None:
        exclude_groups = ["WS"]

    texts: dict[str, str] = {}
    data_path = os.path.realpath(data_dir)

    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    for dirpath, _, filenames in os.walk(data_path):
        # Folder name relative to data_dir (None when we are at the root)
        rel = os.path.relpath(dirpath, data_path)
        folder_name: str | None = None if rel == "." else os.path.basename(dirpath)

        for fname in sorted(filenames):
            if not fname.lower().endswith(".txt"):
                continue
            stem  = os.path.splitext(fname)[0]
            label = _derive_label(folder_name, stem)

            # Skip excluded groups (e.g. WS originals)
            group = label.split("_")[0]
            if group in exclude_groups:
                continue

            # Guard against accidental duplicates (same group + sonnet number)
            if label in texts:
                label = f"{label}_dup"

            fpath = os.path.join(dirpath, fname)
            with open(fpath, encoding="utf-8") as fh:
                texts[label] = fh.read()

    if not texts:
        raise ValueError(f"No .txt files found under: {data_path}")

    print(f"[load_texts] Loaded {len(texts)} files:")
    for lbl in sorted(texts):
        print(f"             {lbl}")

    return texts


# ---------------------------------------------------------------------------
# 2. PREPROCESSING
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """
    Lowercase the text, strip punctuation, and split into word tokens.

    Czech note: Python's \\w in Unicode mode matches [a-zA-Z0-9_] *plus* all
    Unicode letters, so á, č, ě, ž, etc. survive intact.  No transliteration
    is applied — 'být' and 'byt' remain distinct tokens, as they should be.

    Apostrophes inside English contractions (don't, 'tis) are removed so each
    contraction becomes a single token.
    """
    # Normalise curly/typographic apostrophes and quotation marks
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", "").replace("\u201d", "")
    # Remove everything that is not a Unicode letter/digit, whitespace, or apostrophe
    text = re.sub(r"[^\w\s']", " ", text.lower())
    tokens = [t.replace("'", "") for t in text.split() if t.replace("'", "")]
    return tokens


def build_token_map(texts: dict[str, str]) -> dict[str, list[str]]:
    """Tokenize all texts and return a {label: [tokens]} dict."""
    return {label: tokenize(raw) for label, raw in texts.items()}


# ---------------------------------------------------------------------------
# 3. MOST FREQUENT WORDS (MFW)
# ---------------------------------------------------------------------------

def get_mfw(token_map: dict[str, list[str]], n: int = 100) -> list[str]:
    """
    Identify the *n* most frequent words across the entire corpus.

    Why use the whole corpus?  We want a shared feature space so that every
    text is represented by the same N dimensions — even if a word never appears
    in a particular text (its frequency is then 0).

    In a mixed Czech–English corpus the MFW will include high-frequency words
    from both languages (Czech: 'a', 'v', 'se', 'na'; English: 'the', 'and',
    'of', 'to').  This is intentional: function words are the backbone of
    Burrows' Delta and they differ systematically between languages and styles.
    """
    corpus_counter: Counter = Counter()
    for tokens in token_map.values():
        corpus_counter.update(tokens)

    return [word for word, _ in corpus_counter.most_common(n)]


# ---------------------------------------------------------------------------
# 3b. SAVE MFW LIST TO CSV
# ---------------------------------------------------------------------------

def save_mfw_csv(mfw: list[str], output_path: str) -> None:
    """Save the MFW list (stopwords in the seminar's terminology) to CSV.

    Columns: rank (1-based), word.
    """
    df = pd.DataFrame({"rank": range(1, len(mfw) + 1), "word": mfw})
    _ensure_dir(output_path)
    df.to_csv(output_path, index=False)
    print(f"[stylometry] MFW list saved → {output_path}")


# ---------------------------------------------------------------------------
# 4. RELATIVE FREQUENCY MATRIX
# ---------------------------------------------------------------------------

def build_frequency_matrix(
    token_map: dict[str, list[str]],
    mfw: list[str],
) -> pd.DataFrame:
    """
    Build a DataFrame of shape (num_texts × num_mfw) containing the *relative
    frequency* of each MFW in each text.

    Relative frequency = count(word, text) / total_words(text)

    Texts where a word never appears get frequency 0.0 — handled naturally
    because Counter.get() defaults to 0.
    """
    rows = {}
    for label, tokens in token_map.items():
        total = len(tokens)
        counter = Counter(tokens)
        rows[label] = {word: counter.get(word, 0) / total for word in mfw}

    freq_df = pd.DataFrame.from_dict(rows, orient="index", columns=mfw)
    freq_df.index.name = "text"
    return freq_df


# ---------------------------------------------------------------------------
# 5. Z-SCORE NORMALISATION
# ---------------------------------------------------------------------------

def compute_zscores(freq_df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform relative frequencies into Z-scores.

    For each MFW w across the corpus:
        z(text, w) = ( freq(text, w) − mean_w ) / std_w

    Z-scoring removes the bias caused by words that are simply more common in
    one language (English 'the' vs. Czech 'a').  After Z-scoring every word
    contributes on the same scale regardless of its absolute frequency.

    Words with zero variance (identical frequency in every text) are set to 0
    to avoid division-by-zero — they carry no discriminating information anyway.
    """
    mean = freq_df.mean(axis=0)
    std  = freq_df.std(axis=0, ddof=1)   # sample standard deviation

    std_safe = std.replace(0, np.nan)
    z_df = (freq_df - mean) / std_safe
    z_df = z_df.fillna(0.0)
    return z_df


# ---------------------------------------------------------------------------
# 6. BURROWS' DELTA (PAIRWISE MANHATTAN DISTANCE ON Z-SCORE VECTORS)
# ---------------------------------------------------------------------------

def burrows_delta(z_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise Burrows' Delta between all texts.

    Delta(A, B) = (1/N) * Σ | z(A, w) − z(B, w) |   for w in MFW

    This is the *mean absolute difference* of Z-score vectors — equivalent to
    the Manhattan (L1) distance divided by N.  A lower Delta means two texts
    are *more* similar in style.
    """
    labels    = z_df.index.tolist()
    n         = len(labels)
    n_feat    = z_df.shape[1]
    z_array   = z_df.values

    delta_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            delta = np.sum(np.abs(z_array[i] - z_array[j])) / n_feat
            delta_matrix[i, j] = delta
            delta_matrix[j, i] = delta

    return pd.DataFrame(delta_matrix, index=labels, columns=labels)


# ---------------------------------------------------------------------------
# 7. SAVE DELTA MATRIX AS CSV
# ---------------------------------------------------------------------------

def save_delta_csv(delta_df: pd.DataFrame, output_path: str) -> None:
    """Save the full symmetric pairwise Delta matrix to a CSV file."""
    _ensure_dir(output_path)
    delta_df.round(4).to_csv(output_path)
    print(f"[stylometry] Delta matrix saved → {output_path}")


# ---------------------------------------------------------------------------
# 8. HIERARCHICAL CLUSTERING — DENDROGRAM
# ---------------------------------------------------------------------------

def cluster_and_plot(
    delta_df: pd.DataFrame,
    output_path: str,
    linkage_method: str = "ward",
    title: str = "Burrows' Delta — Stylometric Dendrogram",
) -> None:
    """
    Perform hierarchical clustering on the Delta distance matrix and save
    a dendrogram.  Leaf labels are coloured by translator/system prefix so
    HT and MT groups are immediately visible.

    Linkage notes:
      'ward'     — minimises within-cluster variance; cleanest clusters but
                   assumes Euclidean geometry (approximation here).
      'complete' — maximum linkage; robust with non-Euclidean metrics; use
                   this if ward produces distorted branch lengths.
    """
    labels = delta_df.index.tolist()
    colours, group_colour = _group_colours(labels)

    condensed = squareform(delta_df.values, checks=False)
    Z = linkage(condensed, method=linkage_method)

    n_texts   = len(labels)
    fig_width = max(14, n_texts * 0.7)
    fig, ax   = plt.subplots(figsize=(fig_width, 8))

    ddata = dendrogram(
        Z,
        labels=labels,
        ax=ax,
        leaf_rotation=45,
        leaf_font_size=9,
        color_threshold=0.7 * max(Z[:, 2]),
    )

    # Colour each leaf label to match its group
    label_to_colour = dict(zip(labels, colours))
    for tick_label in ax.get_xticklabels():
        txt = tick_label.get_text()
        tick_label.set_color(label_to_colour.get(txt, "black"))

    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Texts", fontsize=11)
    ax.set_ylabel("Burrows' Delta (stylistic distance)", fontsize=11)

    # Legend for groups
    legend_handles = [
        mpatches.Patch(color=c, label=g) for g, c in group_colour.items()
    ]
    ax.legend(handles=legend_handles, title="Translator / System",
              loc="upper right", fontsize=8)

    plt.tight_layout()
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[stylometry] Dendrogram saved → {output_path}")


# ---------------------------------------------------------------------------
# 9. MDS — MULTIDIMENSIONAL SCALING
# ---------------------------------------------------------------------------

def mds_plot(
    delta_df: pd.DataFrame,
    output_path: str,
    title: str = "Burrows' Delta — MDS (2D projection)",
) -> None:
    """
    Project the pairwise Delta matrix into 2D using *Classical MDS*
    (also called Principal Coordinate Analysis, PCoA).

    Why MDS for stylometry?
    -----------------------
    MDS takes the precomputed Delta *distance matrix* as direct input and
    finds a 2D layout that best preserves those distances.  Unlike PCA (which
    needs the raw feature matrix), MDS works from the final Delta values — so
    the spatial distances in the plot directly reflect Burrows' Delta.

    Algorithm (numpy only, no sklearn needed):
      1. Square the distance matrix D → D².
      2. Double-centre D² using the centering matrix J = I − (1/n)11ᵀ:
             B = −½ · J · D² · J
      3. Eigendecompose B; the 2D coordinates are the top-2 eigenvectors
         scaled by √eigenvalue.

    The explained variance (stress proxy) of each axis is printed to the
    console so you can judge how well the 2D layout represents the data.
    """
    labels  = delta_df.index.tolist()
    colours, group_colour = _group_colours(labels)

    D  = delta_df.values.astype(float)
    n  = len(labels)

    # Classical MDS / PCoA
    D2 = D ** 2
    J  = np.eye(n) - np.ones((n, n)) / n      # centering matrix
    B  = -0.5 * J @ D2 @ J

    eigenvalues, eigenvectors = np.linalg.eigh(B)
    # eigh returns ascending order → reverse to descending
    idx         = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Explained variance (only positive eigenvalues count)
    pos_eig  = np.maximum(eigenvalues, 0)
    total_ev = pos_eig.sum()
    var1     = pos_eig[0] / total_ev * 100 if total_ev > 0 else 0
    var2     = pos_eig[1] / total_ev * 100 if total_ev > 0 else 0

    coords = eigenvectors[:, :2] * np.sqrt(pos_eig[:2])

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (lbl, col) in enumerate(zip(labels, colours)):
        ax.scatter(coords[i, 0], coords[i, 1], color=col, s=90, zorder=3)
        ax.annotate(
            lbl,
            (coords[i, 0], coords[i, 1]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color=col,
        )

    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(f"MDS Axis 1  ({var1:.1f} % variance)", fontsize=11)
    ax.set_ylabel(f"MDS Axis 2  ({var2:.1f} % variance)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)

    legend_handles = [
        mpatches.Patch(color=c, label=g) for g, c in group_colour.items()
    ]
    ax.legend(handles=legend_handles, title="Translator / System",
              loc="best", fontsize=9)

    plt.tight_layout()
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[stylometry] MDS plot saved → {output_path}")
    print(f"             MDS Axis 1: {var1:.1f} %   Axis 2: {var2:.1f} %  "
          f"(combined {var1+var2:.1f} % of variance)")


# ---------------------------------------------------------------------------
# 10. PCA — PRINCIPAL COMPONENT ANALYSIS ON Z-SCORE VECTORS
# ---------------------------------------------------------------------------

def pca_plot(
    z_df: pd.DataFrame,
    output_path: str,
    n_top_words: int = 10,
    title: str = "Burrows' Delta — PCA of Z-score vectors",
) -> None:
    """
    Project the Z-score feature matrix into 2D using PCA (via SVD).

    Why PCA as a complement to MDS?
    --------------------------------
    MDS shows *how far apart* the texts are.  PCA additionally shows *which
    words* pull them in which direction (via loading arrows / biplot).
    This is valuable for a seminar: you can point to a cluster and say
    "these texts group together because they overuse word X".

    If n_top_words > 0, the top contributing words for PC1 and PC2 are drawn
    as arrows (biplot), scaled for readability.

    Algorithm: mean-centre the Z-score matrix row-wise, then SVD.
    (The Z-score matrix is already column-centred by construction, so only
    a mild row-centring is applied here.)
    """
    labels  = z_df.index.tolist()
    colours, group_colour = _group_colours(labels)

    X = z_df.values.astype(float)
    # Mean-centre rows so PCA focuses on between-text variation
    X = X - X.mean(axis=0)

    U, s, Vt = np.linalg.svd(X, full_matrices=False)

    # Scores (text coordinates in PC space)
    scores = U * s    # shape (n_texts, n_components)

    # Explained variance
    var_explained = (s ** 2) / (s ** 2).sum() * 100
    pc1_var = var_explained[0]
    pc2_var = var_explained[1]

    # Loadings (word contributions to each PC)
    loadings = Vt.T   # shape (n_features, n_components)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (lbl, col) in enumerate(zip(labels, colours)):
        ax.scatter(scores[i, 0], scores[i, 1], color=col, s=90, zorder=3)
        ax.annotate(lbl, (scores[i, 0], scores[i, 1]),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color=col)

    # Biplot arrows — top words by combined PC1+PC2 loading magnitude
    if n_top_words > 0:
        words    = z_df.columns.tolist()
        loading_magnitude = np.sqrt(loadings[:, 0] ** 2 + loadings[:, 1] ** 2)
        top_idx  = np.argsort(loading_magnitude)[-n_top_words:]

        # Scale arrows to ≈ 40 % of the score range for readability
        scale = 0.4 * max(np.abs(scores[:, :2]).max(), 1e-6) / (loading_magnitude[top_idx].max() or 1)
        for idx in top_idx:
            ax.annotate(
                "",
                xy=(loadings[idx, 0] * scale, loadings[idx, 1] * scale),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="dimgrey", lw=1.2),
            )
            ax.text(
                loadings[idx, 0] * scale * 1.08,
                loadings[idx, 1] * scale * 1.08,
                words[idx],
                fontsize=7,
                color="dimgrey",
                ha="center",
            )

    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel(f"PC1  ({pc1_var:.1f} % variance)", fontsize=11)
    ax.set_ylabel(f"PC2  ({pc2_var:.1f} % variance)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)

    legend_handles = [
        mpatches.Patch(color=c, label=g) for g, c in group_colour.items()
    ]
    ax.legend(handles=legend_handles, title="Translator / System",
              loc="best", fontsize=9)

    plt.tight_layout()
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[stylometry] PCA plot saved → {output_path}")
    print(f"             PC1: {pc1_var:.1f} %   PC2: {pc2_var:.1f} %  "
          f"(combined {pc1_var+pc2_var:.1f} % of variance)")


# ---------------------------------------------------------------------------
# 11. HEATMAP OF THE DELTA MATRIX
# ---------------------------------------------------------------------------

def heatmap_plot(
    delta_df: pd.DataFrame,
    output_path: str,
    title: str = "Burrows' Delta — Pairwise Distance Heatmap",
) -> None:
    """
    Render the pairwise Delta matrix as an annotated heatmap with hierarchical
    clustering on both axes (seaborn clustermap).

    This view is complementary to the dendrogram: it shows the exact numeric
    Delta values as a colour gradient, making it easy to spot which pairs of
    texts are unusually close or distant.  The row/column ordering matches the
    dendrogram clustering.
    """
    n   = len(delta_df)
    fig_size = max(8, n * 0.55)

    # clustermap performs its own clustering internally (ward + euclidean)
    g = sns.clustermap(
        delta_df,
        method="ward",
        metric="euclidean",
        cmap="YlOrRd",
        annot=(n <= 20),          # show numbers only for small matrices
        fmt=".2f",
        annot_kws={"size": 7},
        figsize=(fig_size, fig_size),
        linewidths=0.3,
        cbar_kws={"label": "Burrows' Delta"},
    )

    g.fig.suptitle(title, y=1.01, fontsize=13, fontweight="bold")

    _ensure_dir(output_path)
    g.fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(g.fig)
    print(f"[stylometry] Heatmap saved → {output_path}")


# ---------------------------------------------------------------------------
# INTERNAL HELPER
# ---------------------------------------------------------------------------

def _ensure_dir(file_path: str) -> None:
    """Create parent directories for *file_path* if they do not exist."""
    parent = os.path.dirname(os.path.realpath(file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
