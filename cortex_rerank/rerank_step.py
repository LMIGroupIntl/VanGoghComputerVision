"""
rerank_step.py - the rerank step for Cortex text retrieval.

What it does
    Takes the question and the chunks the vector search returned, asks Cohere Rerank 4.0 Fast
    on OCI Generative AI to score every chunk against the question, and returns the best 6.

How to use it
    from rerank_step import rerank_chunks

    chunks = [(ch_id, text), ...]              # the top 100 chunks from the vector search
    best   = rerank_chunks(question, chunks)   # [(ch_id, score), ...] best first, 6 of them

What it needs
    The oci package (pip install oci) and an OCI config file with access to Generative AI
    in Chicago. It makes one call to OCI per question. It does not touch the database.

Run this file on its own to see a small example. No arguments.
"""
import os, warnings

warnings.filterwarnings("ignore", category=FutureWarning)      # urllib3 notice from the oci package
import oci

# ---------------------------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------------------------
RERANK_MODEL   = "cohere.rerank-v4.0-fast"
GENAI_ENDPOINT = "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
COMPARTMENT_ID = "ocid1.compartment.oc1..aaaaaaaalkjzzhsleyqhtnr3e7qsemi5rp3pjtdhrf4rpzmcclue2v24ttsq"   # ArtProject
OCI_CONFIG     = os.path.expanduser(os.path.join("~", ".oci", "config"))
OCI_PROFILE    = "DEFAULT"

KEEP           = 6        # chunks kept after reranking (same number Cortex answers from today)
TEXT_CHARS     = 2000     # characters of each chunk sent to the reranker (220-word chunks are about 1,300)

client = oci.generative_ai_inference.GenerativeAiInferenceClient(
    oci.config.from_file(OCI_CONFIG, OCI_PROFILE), service_endpoint=GENAI_ENDPOINT)


def rerank_chunks(question, chunks):
    """chunks is a list of (ch_id, text). Returns the best KEEP as [(ch_id, score), ...], best first."""
    details = oci.generative_ai_inference.models.RerankTextDetails(
        input=question,
        documents=[(text or "")[:TEXT_CHARS] for _, text in chunks],
        top_n=len(chunks),
        compartment_id=COMPARTMENT_ID,
        serving_mode=oci.generative_ai_inference.models.OnDemandServingMode(model_id=RERANK_MODEL))
    ranks = client.rerank_text(details).data.document_ranks
    return [(chunks[r.index][0], round(r.relevance_score, 4)) for r in ranks[:KEEP]]


if __name__ == "__main__":
    # Small example: an English question, with the answer sitting in a Dutch chunk.
    question = "Where did Van Gogh paint The Potato Eaters?"
    chunks = [
        (1, "In Arles in 1888 Van Gogh painted a series of sunflower still lifes for the room of his friend Gauguin."),
        (2, "Van Gogh schilderde De aardappeleters in 1885 in Nuenen, waar hij toen bij zijn ouders woonde."),
        (3, "Pendant son séjour à Paris, Van Gogh découvre les estampes japonaises et éclaircit sa palette."),
        (4, "Potatoes were a staple food for farm labourers in Brabant throughout the nineteenth century."),
    ]
    for ch_id, score in rerank_chunks(question, chunks):
        print(ch_id, score)
    print("Chunk 2 (the Dutch one) is the one that holds the answer.")
