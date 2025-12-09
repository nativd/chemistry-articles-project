import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Compare question embeddings to chunk embeddings to find best matches
def compare_questions_to_chunks(questions_dict, chunks_dict):
    # Container for final matches for each question
    results = {}

    # Iterate over each question and find the chunk with the highest similarity
    for q_id, q_info in questions_dict.items():
        q_text = q_info["question"]
        q_emb = q_info["embedding"]

        # Initialize tracking of the best similarity and corresponding chunk id
        best_score = -1.0
        best_chunk_id = None

        # Compare the current question embedding to every chunk embedding
        for c_id, c_info in chunks_dict.items():
            c_text = c_info["text"]
            c_emb = c_info["embedding"]

            # Compute similarity between the two embedding vectors
            score = cosine_sim(q_emb, c_emb)

            # If this chunk is a better match, update the best values
            if score > best_score:
                best_score = score
                best_chunk_id = c_id

        # Store the best match information for this question
        results[q_id] = {
            "question": q_text,
            "best_score": best_score,
            "best_chunk_id": best_chunk_id,
            "best_chunk_text": chunks_dict[best_chunk_id]["text"],
        }

    # Return mapping of questions to their best matching chunk info
    return results

# Compute cosine similarity between two vectors
def cosine_sim(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.dot(a, b))