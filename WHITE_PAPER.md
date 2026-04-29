# Orthogonal Concepts from a Personal Wiki: A Draft White Paper

**Status:** draft for discussion  
**Project:** [unmix](README.md) — ICA on LLM embeddings over markdown corpora  
**Spec:** [SPEC.md](SPEC.md)

---

## 1. Purpose

This note explains the *theory* motivating unmix and what the main mathematical objects **mean in practice** when the corpus is a **personal wiki** (here: security- and systems-oriented notes ingested as markdown, chunked by structure, embedded with a modern sentence-style model via Ollama).

The implementation is a proof of concept: it favors **inspectability** over claims of ground-truth “topic discovery.” The goal is to make each transform legible so a human reader can decide whether a component is a stable theme, an artifact of chunking, or a quirk of embeddings.

---

## 2. Problem framing

### 2.1 What we observe

After ingest and chunking, each text segment becomes a row vector \(x_i \in \mathbb{R}^d\) (embedding dimension \(d\), often in the thousands). Row-wise L2 normalization is applied so scale differences between long and short chunks do not dominate purely by magnitude.

Collect rows into a matrix \(X \in \mathbb{R}^{n \times d}\) with \(n\) chunks. Neighbors in embedding space tend to be **semantically similar** chunks: the model was trained so inner products (cosine similarity, after normalization) correlate with paraphrase and topical overlap.

### 2.2 What we would like (informally)

We would like directions in space—not necessarily aligned with single embedding coordinates—along which **many chunks vary together**, and such that different directions correspond to **distinct “concepts”** in the loose, human sense (e.g. “CRS / fuzzing orchestration” vs “VPN / obfuscation” vs “quantum / policy”).

Classical **Principal Component Analysis (PCA)** and **Independent Component Analysis (ICA)** are two different answers to related but not identical questions. unmix applies **PCA then FastICA**, which is a standard computational pattern when \(d\) is large and noise and sampling issues matter.

---

## 3. Idealized generative story (and its limits)

### 3.1 Linear mixing (the textbook picture)

ICA is often introduced with a *linear mixing* model:

\[
x = A s
\]

where \(s\) is a vector of **latent sources** (assumed mutually independent before mixing), and \(A\) is a mixing matrix. Observations \(x\) are mixed; **ICA estimates a demixing matrix** \(W\) so that \( \hat{s} = W x \) recovers components whose entries behave “more like independent signals” than the raw coordinates of \(x\).

For text embeddings, this model is **not literally true**. Chunks are not a linear mixture of independent word-level sources in \(\mathbb{R}^d\). Nevertheless, ICA can still act as a **useful nonlinear coordinate search** on top of a smooth representation: it finds projections whose **histograms are far from Gaussian**, which often correlates with structure (clustering, outliers, repeated boilerplate) in the data.

### 3.2 Why PCA comes first

With \(d\) large, PCA serves three pragmatic roles:

1. **Denoising / concentration:** much variance often lies in a lower-dimensional subspace aligned with dominant correlations across chunks.
2. **Stability and cost:** FastICA is run on \(X_{\text{pca}} \in \mathbb{R}^{n \times k}\) with \(k \ll d\), which is cheaper and can reduce ill-conditioning.
3. **Decorrelation:** PCA scores are uncorrelated (orthogonal in the Euclidean geometry induced after centering). That is a different notion from **statistical independence**, which ICA targets next.

---

## 4. Principal Component Analysis (PCA)

### 4.1 What “principal” means

PCA finds **orthogonal directions** (in centered feature space) that **maximize variance** sequentially:

- The first principal component is the direction along which the projected data have the largest variance.
- Each subsequent component is orthogonal to the previous ones and captures the next largest remaining variance.

Equivalently, under Gaussian assumptions, PCA aligns with the **eigendecomposition of the covariance** of \(X\). The **scree plot** and **cumulative explained variance** answer: “How much of the gross geometric spread of the corpus is captured by the first \(k\) axes?”

### 4.2 What PCA does *not* guarantee

- **Not semantics by itself:** the direction of maximum variance can be “length of note,” “YAML frontmatter density,” “list of links,” or any dominant formatting pattern—not a human topic label.
- **Not independence:** uncorrelated Gaussian components are independent, but real text is not Gaussian and uncorrelation ≠ independence in general.

So PCA is best read as **geometry of the embedding cloud**: where the bulk of the corpus lives and which axes explain most spread.

### 4.3 In the wiki corpus

For a heterogeneous wiki (articles, logs, index pages), PCA often captures **broad factors of variation**: e.g. long curated summaries vs short “concepts” sections vs operational log lines. The 2D scatter of PCA scores is a sanity check: are there visible clusters, heavy tails, or a single dense blob?

---

## 5. Independent Component Analysis (ICA)

### 5.1 What “statistical” means here

ICA searches for linear combinations of the **inputs to the ICA step** (here, PCA scores) such that the resulting **component activations across chunks** look as **non-Gaussian** as possible, in a sense made precise by the algorithm (FastICA uses contrast functions related to **kurtosis**).

Informally:

- **Gaussian** bulk variation is treated as uninteresting “Gaussian noise” in the ICA objective.
- **Heavy tails, skew, multimodality** in the activation histogram for a column of \(S\) are treated as evidence that that projection is picking up **structured** behavior: a subset of chunks strongly drives the tail.

This is why the PoC inspects **per-component kurtosis** and activation histograms.

### 5.2 Relation to “orthogonal concepts”

The product name “orthogonal” is easy to over-read:

- **PCA** components are orthogonal in the standard inner product of the centered data space.
- **ICA** in FastICA with whitening seeks **independent** components; in common formulations the estimated \(S\) has **uncorrelated** columns after whitening, but the selling point is **independence / non-Gaussianity**, not geometric orthogonality in the original embedding space.

Operationally, a “concept” in unmix means: **a column of \(S\)** together with the **chunks at the tails** of that column (high positive and high negative activation). Those tails are the evidence a human uses to name the component.

### 5.3 Sign and scale

ICA components are identified up to **sign and permutation**: flipping the sign swaps “top” and “bottom” activations without changing the latent line. Interpretation should treat **both tails** as evidence about what contrasts the component encodes.

---

## 6. Corpus sample: what a component can look like

The following is **illustrative**, taken from an actual `unmix inspect ica --component 1` run on a local wiki mirrored under markdown paths such as `…/wiki/sources/…`. It is **not** a validated causal claim—only a reading aid.

**Observed behavior (ICA component 1):**

- **Strong positive activations** concentrated on chunks discussing **OSS-CRS**, **Cyber Reasoning Systems**, orchestration, and related “open security automation” framing (including repository guide material and paper-style summaries).
- **Strong negative activations** on chunks that are **operationally different**: an **AmneziaWG / WireGuard / DPI** concepts section, a **quantum / AI strategy recalibration** note, **DNN fault-injection** concepts, a short **ingestion log** line, and an **LLM fuzzing** source-info block.

A reasonable human gloss is that this component contrasts a **“CRS / large-scale automated reasoning & OSS security pipelines”** pole against **other security subtopics** that share vocabulary at the embedding level but differ in narrative and entities.

That gloss can be wrong if:

- chunk boundaries merge unrelated sections (chunking artifact),
- the embedding model conflates distinct themes,
- sample size is modest relative to \(k\) ICA components (risk of **overfitting** the contrast function to noise).

Hence the insistence on **per-stage inspection** in the spec.

---

## 7. End-to-end reading guide for practitioners

| Stage | Question it helps answer |
|-------|---------------------------|
| Ingest / chunk | What raw material entered? Are index or log pages dominating counts? |
| Embed (normalized) | Is the representation sane (finite norms, plausible similarity)? |
| PCA | How concentrated is variance? Is low-dimensional projection defensible? |
| ICA | Which projections show **strong non-Gaussian** activations? |
| Interpret | What **text** lives at the tails of each \(S_j\)? Does a label stick? |

---

## 8. Limitations (explicit)

- **No causal identification:** ICA components are statistical constructs, not latent causes of reading behavior or of the world.
- **Linear demixing of nonlinear embeddings:** the chain is heuristic; theory for i.i.d. linear mixtures does not transfer verbatim.
- **Corpus bias:** a wiki about security research will yield security-flavored components; that reflects the corpus, not universality.
- **PoC scope (see SPEC):** no incremental updates, no SAE/overcomplete dictionaries, no web UI—this document matches that scope.

---

## 9. Suggested further reading

- Hyvärinen, Karhunen, Oja: *Independent Component Analysis* (book) — foundations of ICA and FastICA.
- Olshausen & Field (1996) — sparse coding intuition (historical connection to “parts” in signals; not implemented here).
- Documentation for **scikit-learn** `PCA` and `FastICA` for the exact defaults and whitening behavior used in code.

---

## 10. Document control

| Field | Value |
|-------|--------|
| Format | Markdown draft |
| Location | Repository root (`WHITE_PAPER.md`) |
| Next revision | Tighten with measured numbers from one frozen run (variance explained, \(n\), \(d\), \(k\)); add figures by reference to `data/` plots |
