# 1:N face search over embeddings: top-k and identify

The search half of 1:N face identification, written plainly: rank a gallery by similarity and decide, with a threshold and a margin over the runner-up.

## Usage

Needs Python 3.8 or newer and nothing else. From the repository folder:

```bash
cd face-embedding-search-topk
python -m unittest discover -s tests
```

## Usage

```python
from topk import identify

result = identify(
    [0.9, 0.1, 0.0],
    [{'id': 'alice', 'vector': [0.88, 0.12, 0.02]},
     {'id': 'bob', 'vector': [0.1, 0.95, 0.1]},
     {'id': 'carol', 'vector': [0.2, 0.2, 0.9]}],
    0.9,
    0.05,
)
print(result)
```

Result:

```json
{
  "matched": true,
  "reason": null,
  "id": "alice",
  "best": {
    "id": "alice",
    "score": 0.9994373703110625
  },
  "runner_up": {
    "id": "carol",
    "score": 0.23411436705040878
  }
}
```

Or from the command line:

```bash
python -m topk '[0.9,0.1,0.0]' '[{"id":"alice","vector":[0.88,0.12,0.02]},{"id":"bob","vector":[0.1,0.95,0.1]},{"id":"carol","vector":[0.2,0.2,0.9]}]' 0.9 0.05
```

## API

- `l2_normalize(v)`
- `cosine(a, b)`
- `top_k(query, gallery, k=5)`
- `identify(query, gallery, threshold=0.8, margin=0.05)`

## How it works

- `top_k` scores every gallery entry against the query with cosine similarity and returns the best k, highest first.
- `identify` accepts the top hit if its score reaches the threshold and it beats the runner-up by at least the margin. Otherwise it says why it did not: below threshold, or ambiguous.
- Vectors are normalised on the way in, so embeddings of any length work as long as they all share it.
- Exact brute-force search. It is fast enough for galleries of tens of thousands of faces, and a good baseline to test an index against.

## Known limits

- Scores and thresholds are only meaningful for the model that produced the embeddings.
- Brute force does not scale to millions of entries. At that point use an approximate nearest neighbour index and keep this as the reference.
- Embeddings are biometric data. Store and transmit them accordingly.

## Contributing

The shared test cases live in `tests/cases.json` and run with plain `python -m unittest discover -s tests`. The same cases are used by the Python, Node and browser versions of this tool, so the three stay in step.

## Beyond this repo

FaceOnLive's face recognition SDK extracts the templates and includes a gallery with 1:N search, so this module is most useful as a transparent reference and for testing.

[FaceOnLive](https://faceonlive.com) · [GitHub](https://github.com/FaceOnLive)

## License

MIT, see [LICENSE](LICENSE).
