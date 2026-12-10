# Rerank step for Cortex text retrieval

This adds one step after the vector search: pull 100 chunks instead of 6, let Cohere Rerank 4.0 Fast (on OCI) re-order them against the question, and keep the best 6. It was tested as a fix for the cross-language problem, where a question asked in a different language from the sources gets the wrong chunks.

## Files

| File | What it is |
|---|---|
| `rerank_step.py` | The rerank step. One function, nothing else. |
| `Reranking test for cross-language retrieval in Cortex.pdf` | Results of the first test: questions asked in English, French, Dutch and Japanese. |
| `Japanese source test for reranking in Cortex.pdf` | Results of the second test: English questions with the gold passage translated into Japanese. |
| `rerank_test_results.xlsx` | The data behind both PDFs: every question, its gold passage, and the chunk IDs and ranks today and after reranking. |

## Using rerank_step.py

**Setup**

- `pip install oci`
- An OCI config file at `~/.oci/config` with access to Generative AI in Chicago.
- The model, endpoint, compartment and config path are constants at the top of the file.

**Quick check**

Run `python rerank_step.py`. It reranks four short example texts for an English question and prints the chunk number and score for each. Chunk 2, the Dutch one, holds the answer.

**In the pipeline**

```python
from rerank_step import rerank_chunks

chunks = [(ch_id, text), ...]              # top 100 chunks from the vector search
best   = rerank_chunks(question, chunks)   # [(ch_id, score), ...] best first, 6 of them
```

Then build the prompt from those 6 chunk IDs the same way as today. The function does not touch the database.

## How it was tested

So the results can be reproduced:

- **Pool:** the top 100 chunks by vector distance, with no similarity cutoff.
- **Question:** embedded and sent to the reranker as written. The router's rewrite was not used.
- **Chunk text:** the first 2,000 characters of `ch_content`. The 220-word chunks are about 1,300 characters, so that is the whole chunk.
- **Kept:** the 6 highest rerank scores.
- **Questions:** 97 narrow evaluation questions on the DEV3 Van Gogh index.
- **First test:** each question asked in English, French, Dutch and Japanese (388 searches).
- **Second test:** each question asked in English, with the chunk that holds its gold passage translated into Japanese by Command A and put in place of the original. Nothing was written to DEV3.

## Results

The score in both tests is whether the gold passage is in the final 6 chunks.

### Questions in other languages

| | Today (top 6) | Reranked from 100 |
|---|---|---|
| English questions | 84% | 93% |
| French questions | 76% | 93% |
| Dutch questions | 79% | 90% |
| Japanese questions | 69% | 91% |
| All 388 searches | 77% | 91% |

### Japanese sources

| English questions, gold passage in | Today (top 6) | Rerank from 30 | Rerank from 50 | Rerank from 100 |
|---|---|---|---|---|
| Its original language | 84% | 92% | 92% | 93% |
| Japanese | 40% | 65% | 70% | 79% |

- Reranking helps a lot here, but it does not close the gap.
- When the Japanese chunk was among the 100 pulled, reranking put it in the final 6 in 77 of 79 cases.
- For 18 of the 97 questions the Japanese chunk never reached the top 100, so the reranker never saw it. What is left is a search problem, and depth matters more than it does for the European languages.
- The Japanese chunk scores about 0.08 lower in similarity than the original, and 16 of 97 fall under the 0.40 cutoff.

### Time and cost

- **Time:** about 0.4 seconds added per question.
- **Cost:** $0.002 per question. OCI Cost Analysis for the test day shows one search unit per call, including the calls with 100 chunks.

## Checking an integration

`rerank_test_results.xlsx` works as an answer key. Take any row on the Results sheet, run the question through the reranked pipeline, and compare the 6 chunk IDs with the "Top 6 reranked from 100" column. With the settings above they should match.

Through the router the chunk IDs will differ somewhat, since the router rewrites the question before the search.

## Notes

- **PL/SQL:** `DBMS_VECTOR.RERANK` does not list OCI Generative AI as a provider. The likely route is `DBMS_CLOUD.SEND_REQUEST` to the OCI rerankText endpoint. That route has not been tested.
- **New chunking:** the cost of one unit per question holds for chunks under about 500 tokens. Longer chunks may be counted as more than one document, so it is worth checking the bill after the first run on new chunks.
- **Slow calls:** about 1 rerank call in 40 took over 2 seconds.
- **Japanese sources are a best case.** The Japanese chunks are translations, which are likely easier to match than real Japanese art-history writing. Real Japanese documents, and how the chunking rule handles Japanese text, have not been tested.
