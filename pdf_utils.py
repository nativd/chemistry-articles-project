import re
import fitz  

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Reads PDF and returns raw text
    """

    doc = fitz.open(pdf_path)
    full_text = ""

    for page in doc:
        full_text += page.get_text()

    doc.close()

    """ 
    Optionally, write the extracted text to a file for inspection 
    """
    # with open("extracted_output.txt", "w", encoding="utf-8") as f:
    #     f.write(full_text) 
       
    return full_text


def clean_text(text: str) -> str:
    """
        Cleans text:
        1. Removes references in parentheses (e.g., [12], (Fig. 3))
        2. Removes extra spaces
        3. Removes unnecessary characters
    """
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\(\d+\)", "", text)

    text = re.sub(r"\(Fig\.?\s*\d+\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(Table\.?\s*\d+\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(Eq\.?\s*\d+\)", "", text, flags=re.IGNORECASE)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_and_clean(pdf_path: str) -> str:
    """
        A convenient function that combines:
        1. Reading a PDF
        2. Cleaning text
        Returns clean text ready for processing
    """
    raw_text = extract_text_from_pdf(pdf_path)
    clean = clean_text(raw_text)
    return clean



def split_into_chunks(text, chunk_size):
    """
    Splits the input text into chunks of specified size.
    
    Parameters:
    text (str): The input text to be split into chunks.
    chunk_size (int): The maximum number of words per chunk.

    Returns:
    list: A list containing the text chunks.
    """
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)
        start = end

    return chunks

