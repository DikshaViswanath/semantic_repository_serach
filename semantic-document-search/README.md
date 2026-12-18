# Semantic Document Search Engine

A small, reproducible Python mini-lab implementing lexical document search and an optional learned-embedding search extension over eight fictional workshop descriptions.

## Requirements and execution mode

- Python 3.10 or newer.
- Core lexical search and tests run locally/offline using the Python standard library.
- Learned semantic search uses `sentence-transformers/all-MiniLM-L6-v2` and downloads the model the first time it is used. It can then run locally from the model cache.
- No API key or `.env` file is needed. OpenAI/Gemini are described with pseudocode only.
- The lexical Counter index and dense Sentence Transformer vectors are separate; never compare their raw vector values directly.

## Folder structure

```text
semantic-document-search/
├── data/workshops.csv
├── src/
│   ├── document_manager.py
│   ├── lexical_search.py
│   ├── run_search.py
│   ├── vector_math.py
│   └── vector_search.py
├── tests/test_search.py
├── evaluation.csv
├── requirements.txt
└── README.md
```

## Setup on Windows (PowerShell or VS Code terminal)

```powershell
py -m venv venv
venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

The optional `sentence-transformers` package is included in requirements. If you only want the offline lexical version, you can skip installing it.

## Exact execution commands

Run lexical search from the project root:

```powershell
py -m src.run_search
```

Run the vector math exercise:

```powershell
py -m src.vector_math
```

Run tests:

```powershell
py -m unittest discover -s tests -v
```

Run the learned embedding extension (after installing requirements and allowing the model download):

```powershell
py -c "from pathlib import Path; from src.document_manager import load_records; from src.vector_search import SemanticSearch; r=load_records(Path('data/workshops.csv')); s=SemanticSearch(r); print(s.index_metadata()); print(s.search('How can I keep online accounts safe from scams?'))"
```

## Dataset

`data/workshops.csv` contains eight fictional records. Each record has a stable ID, title, category, date, rare course code, and description. The indexed text is the title, category, course code, and description. The date is metadata and is not part of the searchable text.

## How lexical search works

1. Convert query and document text to lowercase tokens.
2. Build a token-frequency `Counter` for each document.
3. Add a small explicit synonym expansion for selected terms.
4. Compute cosine similarity between the query Counter and each document Counter.
5. Sort by descending score, then by record ID for deterministic tie-breaking.
6. Return the top three records with IDs, titles, and scores.

The misspelling example uses a small vocabulary-based fuzzy correction (for example, `cybersecurty` is corrected toward `cybersecurity`). This is deliberately limited and is not a general spellchecker.

### Six required query demonstrations

Run `py -m src.run_search`. It prints the top three results and scores for:

| Query type | Query | Expected useful target |
|---|---|---|
| Exact | `Python data analysis` | W01 |
| Synonym | `server API services` | W02 |
| Misspelling | `cybersecurty password safety` | W03 |
| Out of domain | `underwater basket weaving` | No meaningful match; inspect low scores and reject |
| Rare course code | `GT099` | W08 |
| Paraphrase | `How can I keep online accounts safe from scams?` | W03 |

**Important interpretation:** the lexical engine always returns up to three rows, including for unrelated input. A real application should apply a minimum score threshold and return “No relevant result” when every score is too low. The threshold must be calibrated on held-out examples rather than chosen to make one demo look good.

### Lexical versus semantic paraphrase

For `How can I keep online accounts safe from scams?`, the expected semantic result is W03 (Introduction to Cybersecurity). Lexical matching can find overlapping words such as `safe`/`safety` and `accounts`, but it does not inherently understand that “scams” is related to phishing or that “keep accounts safe” expresses cybersecurity intent. A learned embedding model can place paraphrases near one another even when they share few exact words. Conversely, exact rare tokens such as `GT099` are often better handled by lexical search because an embedding model may not treat an identifier as meaningful language.

## Learned embedding extension

`src/vector_search.py` implements the optional Sentence Transformers version using `sentence-transformers/all-MiniLM-L6-v2`.

- `SentenceTransformer.encode(..., normalize_embeddings=True)` produces normalized dense vectors.
- Similarity is computed with a dot product, equivalent to cosine similarity for normalized vectors.
- The model identifier is recorded in `index_metadata()` along with vector type and record count.
- The dense vectors are held in their own `vectors` dictionary and are never mixed with `Counter` vectors.

A learned model can improve ranking for paraphrases, conceptual similarity, and vocabulary mismatch. Exact keyword search may be preferable for course codes, dates, names, acronyms, and strict filters. For a fair report, run the same six queries through both engines and compare top-three IDs. Record the actual model identifier and actual output from the machine used for the demonstration. Model output may vary slightly by model revision.

## OpenAI and Gemini embedding pseudocode

The following is provider-neutral pseudocode. It deliberately does not contain credentials.

```text
INDEXING:
  selected_model = "provider-specific-embedding-model"
  records = load_workshop_records()
  vectors = embedding_api.embed(
      model=selected_model,
      texts=[record.searchable_text for record in records]
  )
  vector_index.upsert(
      ids=[record.id for record in records],
      vectors=vectors,
      metadata={
          "title": record.title,
          "category": record.category,
          "date": record.date,
          "course_code": record.course_code,
          "embedding_model": selected_model
      }
  )
  save_index_metadata({
      "embedding_model": selected_model,
      "vector_dimension": length(vectors[0]),
      "vector_type": "dense_embedding"
  })

QUERYING:
  metadata = load_index_metadata()
  assert query_model == metadata.embedding_model
  query_vector = embedding_api.embed(
      model=metadata.embedding_model,
      texts=[user_query]
  )
  results = vector_index.query(
      vector=query_vector,
      top_k=3,
      include_metadata=true
  )
  display result IDs, similarity scores, and metadata
```

Use the same compatible embedding model and dimensions for indexing and querying. Do not silently change models without re-embedding the corpus.

## Semantic representation and vector spaces

Three illustrative two-dimensional points:

- A = (1, 0)
- B = (0.8, 0.2)
- C = (0, 1)

Take A as the query direction. B is closest to A under both cosine similarity and Euclidean distance.

```text
y
1.0  C(0,1)
     |
0.2  |                         B(0.8,0.2)
     |
0.0  +-------------------------A(1,0)---- x
     0                         1
```

These are teaching vectors, not actual sentence embeddings.

## Cosine similarity and distance calculation

For query vector q = (1, 0):

- d1 = (1, 1): dot product = 1; norms = 1 and √2. Cosine = 1/√2 = **0.7071**.
- d2 = (0, 1): dot product = 0. Cosine = **0.0000**.

Euclidean distances from q:

- Distance to d1 = √((1−1)² + (0−1)²) = **1.0000**.
- Distance to d2 = √((1−0)² + (0−1)²) = **√2 = 1.4142**.

Both measures rank d1 closer. Cosine measures direction; Euclidean distance measures geometric separation and is affected by vector magnitude.

## Semantic search and display decision

Example relevant queries:
1. `How do I defend my accounts from phishing?` → W03 should be a relevant result.
2. `Build a backend service in Python` → W02 should be relevant.
3. `How can I train a model to classify examples?` → W04 should be relevant.
4. Unrelated: `underwater basket weaving` → no result should be displayed if all scores are below a validated relevance threshold.

The semantic extension returns similarity scores, but the final display decision should use a threshold validated on separate examples. Do not assume a universal threshold: score distributions differ by model and corpus.

## Vector database record design

| Field | Storage | Reason |
|---|---|---|
| id | Stable ID / primary key | Upsert, retrieval, deletion |
| title | Metadata and searchable text | Display and retrieval |
| category | Metadata and optional searchable text | Filtering and context |
| date | Metadata | Date filters and display |
| course_code | Metadata and searchable text | Exact code lookup |
| description | Embedded searchable content | Semantic meaning |
| embedding_model | Index metadata | Reproducibility and compatibility |

For this eight-record offline lab, a Python dictionary is sufficient. FAISS, ChromaDB, or Pinecone would be unnecessary overhead.

## Insert, replace, query, delete exercise

`DocumentManager` uses stable IDs:

1. Insert T-A and T-B → index size 2.
2. Replace T-A using the same ID → index size remains 2.
3. Query `cake icing` → T-A is retrieved with its updated title.
4. Delete T-A → index size 1.
5. Query `sourdough bread` → T-A is absent.

`DocumentManager.insert()` is an upsert: it inserts a new ID or replaces an existing ID. `update()` modifies an existing ID only. Deletion removes both the stored record and its lexical index entry. The semantic class provides corresponding upsert and delete operations.

## FAISS vs ChromaDB vs Pinecone

| Feature | FAISS | ChromaDB | Pinecone |
|---|---|---|---|
| Type | Local vector similarity library | Vector database | Managed hosted vector database |
| 30-record offline project | Excellent; simple local index | Good; convenient metadata and persistence | Overkill; requires hosted service |
| Large hosted application | Possible with custom infrastructure | Possible with deployment and operations | Strong fit for managed scaling |
| Metadata/filtering | Usually managed separately | Built-in metadata support | Built-in metadata filtering |
| Hosting | Self-managed | Local or self-hosted | Managed cloud |
| Migration condition | Move when metadata, persistence, multi-user access, or operations become difficult | Move when scale, latency, availability, or managed operations exceed deployment capacity | Choose when managed hosted operations and scaling justify service cost |

Migration condition: keep the simple local implementation for this lab. Consider ChromaDB when persistent metadata-aware local retrieval becomes useful; consider Pinecone when a production hosted service needs managed scaling and operations. FAISS is a strong local similarity-search library but requires you to build surrounding storage and metadata workflows.

## Test and evidence record

The test suite uses separate fixture records (bread baking and gardening), rather than reusing the workshop CSV examples.

`evaluation.csv` contains the recorded execution outcomes for T01–T03. Re-run the exact test command on your machine before submission and update the file if your environment produces different results.

## Known limitations

- The lexical synonym and typo dictionaries are intentionally small and domain-specific.
- The lexical engine returns top results even for unrelated queries; a production system needs a relevance threshold and a “no result” decision.
- Sentence Transformers requires a first-time model download unless the model is already cached.
- The sample dataset has only eight records; rankings and thresholds are not statistically representative.
- The demo manager is in-memory and does not persist updates between program runs.
- OpenAI and Gemini are represented as pseudocode, not live API integrations.

## Security and reproducibility

No credentials are required. Do not commit `.env`, private data, model caches, or the virtual environment. The dataset is synthetic and fictional.


## Recorded local execution evidence

- Test command exit code: `0`.
- Unit test summary: `OK`.
- Full test log: `test_output.txt`.
- Full six-query lexical output: `query_output.txt`.
