# Import required libraries and helper modules
import json
from compare_embeddings import compare_questions_to_chunks
from sentence_transformers import SentenceTransformer
from pdf_utils import extract_and_clean, split_into_chunks
from pathlib import Path



# Main entry point: orchestrates loading data, embedding, and comparison
def main():

    print("inside main2")
    # Load questions from a JSON file (UTF-8)
    with open("questions.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Extract question list from loaded JSON
    questions = data["questions_test"]

    # Initialize sentence transformer model for embedding generation
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Prepare a dictionary to store question embeddings and original text
    questions_dict = {}

    # Encode each question into an embedding and store with an ID
    for index, q in enumerate(questions):
        emb = model.encode(q, normalize_embeddings=True)
        questions_dict[index+1] = {
            "question": q,
            "embedding": emb
        }

    # Define the folder containing PDF files to process
    folder = Path(r"C:\Users\osher\Desktop\projects\chemistry articles project\pdfs")
    print(f"Processing PDFs in folder: {folder}")


    # Process each PDF file in the specified folder
    for pdf_path in folder.glob("*.pdf"):
        print(f"\n=== Processing: {pdf_path.name} ===")
        results = extract_and_clean(str(pdf_path))
        text = extract_and_clean(pdf_path)

        # Split the extracted text into smaller chunks for comparison
        chunks = split_into_chunks(text, chunk_size=350)
        print(f"Total chunks created: {len(chunks)}")

        # Prepare a dictionary to store chunk text and embeddings
        chunks_dict = {}

        # Encode each text chunk into an embedding and store with an ID
        for i, chunk in enumerate(chunks):
            emb = model.encode(chunk, normalize_embeddings=True)  # this is a numpy array
            chunks_dict[i+1] = {
                "text": chunk,
                "embedding": emb
            }


        # Compare question embeddings to chunk embeddings to find best matches
        results = compare_questions_to_chunks(questions_dict, chunks_dict)

        # Print the best matching chunk and score for each question
        for q, info in results.items():
            print("\nQuestion:", q)
            print(info["question"])
            print("Best score:", info["best_score"])
            print("Best matching chunk:", info["best_chunk_id"])



# Run main when the script is executed directly
if __name__ == "__main__":
    print("running main2")
    main()
