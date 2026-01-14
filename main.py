"""
Educational LLM & RAG Demo Application
Demonstrates how Large Language Models and Retrieval-Augmented Generation work.
"""

import os
import json
import math
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import tiktoken
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from PyPDF2 import PdfReader

load_dotenv()

app = FastAPI(title="LLM & RAG Educational Demo")

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Initialize ChromaDB with persistent storage
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)

# Initialize tiktoken encoder
encoder = tiktoken.encoding_for_model("gpt-4o-mini")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


class TokenizeRequest(BaseModel):
    text: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class AskRequest(BaseModel):
    query: str
    top_k: int = 3


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 150
    temperature: float = 0.7
    top_p: float = 1.0


@app.get("/")
async def root():
    """Serve the main HTML page."""
    return FileResponse("static/index.html")


@app.post("/api/tokenize")
async def tokenize(request: TokenizeRequest):
    """
    Tokenize input text and return detailed breakdown.
    Shows how LLMs see text as tokens, not words.
    """
    text = request.text
    if not text:
        return {"tokens": [], "token_count": 0, "breakdown": []}

    tokens = encoder.encode(text)

    # Create visual breakdown showing each token
    breakdown = []
    for token_id in tokens:
        token_text = encoder.decode([token_id])
        breakdown.append({
            "id": token_id,
            "text": token_text,
            "display": repr(token_text)[1:-1]  # Show escape sequences
        })

    return {
        "tokens": tokens,
        "token_count": len(tokens),
        "breakdown": breakdown,
        "original_length": len(text),
        "explanation": f"Your {len(text)} characters became {len(tokens)} tokens. The model processes these numerical IDs, not the original text."
    }


@app.post("/api/generate")
async def generate_with_logprobs(request: GenerateRequest):
    """
    Generate text with logprobs to show token-by-token probability.
    Demonstrates how LLMs predict the next token with probabilities.
    """
    prompt = request.prompt.strip()
    if not prompt:
        return {"error": "Please provide a prompt"}

    # Tokenize the input for display
    input_tokens = encoder.encode(prompt)
    input_breakdown = []
    for token_id in input_tokens:
        token_text = encoder.decode([token_id])
        input_breakdown.append({
            "id": token_id,
            "text": token_text,
            "display": repr(token_text)[1:-1]
        })

    async def generate():
        # First, yield the tokenized input
        yield json.dumps({
            "type": "input_tokens",
            "tokens": input_breakdown,
            "token_count": len(input_breakdown)
        }) + "\n"

        # Call OpenAI with logprobs enabled
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            logprobs=True,
            top_logprobs=5,  # Show top 5 alternatives
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content and chunk.choices[0].logprobs:
                logprobs_content = chunk.choices[0].logprobs.content
                if logprobs_content:
                    for token_logprob in logprobs_content:
                        # Convert log probability to percentage
                        prob = math.exp(token_logprob.logprob) * 100

                        # Get alternatives
                        alternatives = []
                        if token_logprob.top_logprobs:
                            for alt in token_logprob.top_logprobs:
                                alt_prob = math.exp(alt.logprob) * 100
                                alternatives.append({
                                    "token": alt.token,
                                    "probability": round(alt_prob, 1)
                                })

                        yield json.dumps({
                            "type": "token",
                            "token": token_logprob.token,
                            "probability": round(prob, 1),
                            "alternatives": alternatives
                        }) + "\n"

        yield json.dumps({
            "type": "done",
            "explanation": "Each token was chosen based on probability. The model calculated a probability distribution over all possible tokens and sampled from it."
        }) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Split text into chunks of approximately chunk_size tokens with overlap.
    """
    tokens = encoder.encode(text)
    chunks = []

    start = 0
    chunk_index = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = encoder.decode(chunk_tokens)

        chunks.append({
            "text": chunk_text,
            "token_count": len(chunk_tokens),
            "index": chunk_index
        })

        chunk_index += 1
        start = end - overlap if end < len(tokens) else len(tokens)

    return chunks


def extract_text_from_file(file: UploadFile) -> str:
    """Extract text content from uploaded file."""
    filename = file.filename.lower()
    content = file.file.read()

    if filename.endswith('.txt') or filename.endswith('.md'):
        return content.decode('utf-8')
    elif filename.endswith('.pdf'):
        file.file.seek(0)
        reader = PdfReader(file.file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Use .txt, .md, or .pdf")


def get_embedding(text: str) -> list[float]:
    """Generate embedding for text using OpenAI."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document, chunk it, and generate embeddings.
    Demonstrates the 'indexing' phase of RAG.
    """
    # Check file count limit
    existing_docs = collection.get()
    unique_filenames = set(m.get("filename") for m in existing_docs.get("metadatas", []) if m)

    if len(unique_filenames) >= 5 and file.filename not in unique_filenames:
        raise HTTPException(
            status_code=400,
            detail="Maximum 5 documents allowed for demo. Clear existing documents first."
        )

    # Extract text
    text = extract_text_from_file(file)

    if not text.strip():
        raise HTTPException(status_code=400, detail="File appears to be empty or unreadable.")

    # Chunk the text
    chunks = chunk_text(text)

    # Generate embeddings and store in ChromaDB
    for chunk in chunks:
        chunk_id = f"{file.filename}_{chunk['index']}"

        # Check if this chunk already exists
        existing = collection.get(ids=[chunk_id])
        if existing['ids']:
            collection.delete(ids=[chunk_id])

        embedding = get_embedding(chunk['text'])

        collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[chunk['text']],
            metadatas=[{
                "filename": file.filename,
                "chunk_index": chunk['index'],
                "token_count": chunk['token_count']
            }]
        )

    return {
        "filename": file.filename,
        "total_tokens": sum(c['token_count'] for c in chunks),
        "chunk_count": len(chunks),
        "message": f"Document split into {len(chunks)} chunks and embedded into vector space.",
        "explanation": "Each chunk is now a 1536-dimensional vector. Similar meanings cluster together in this space, regardless of exact wording."
    }


@app.get("/api/documents")
async def list_documents():
    """List all uploaded documents with their chunk information."""
    all_data = collection.get()

    if not all_data['ids']:
        return {"documents": [], "total_chunks": 0}

    # Group by filename
    documents = {}
    for i, metadata in enumerate(all_data['metadatas']):
        filename = metadata['filename']
        if filename not in documents:
            documents[filename] = {
                "filename": filename,
                "chunks": [],
                "total_tokens": 0
            }
        documents[filename]['chunks'].append({
            "index": metadata['chunk_index'],
            "token_count": metadata['token_count']
        })
        documents[filename]['total_tokens'] += metadata['token_count']

    return {
        "documents": list(documents.values()),
        "total_chunks": len(all_data['ids'])
    }


@app.delete("/api/documents")
async def clear_documents():
    """Clear all documents from the vector store."""
    all_ids = collection.get()['ids']
    if all_ids:
        collection.delete(ids=all_ids)
    return {"message": "All documents cleared.", "deleted_count": len(all_ids)}


@app.post("/api/search")
async def semantic_search(request: SearchRequest):
    """
    Perform semantic search - find chunks by meaning, not keywords.
    Demonstrates the 'retrieval' phase of RAG.
    """
    if collection.count() == 0:
        return {
            "results": [],
            "message": "No documents uploaded yet. Upload some documents first."
        }

    # Embed the query
    query_embedding = get_embedding(request.query)

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(request.top_k, collection.count())
    )

    # Format results with similarity percentages
    formatted_results = []
    for i in range(len(results['ids'][0])):
        # ChromaDB returns distances; convert to similarity percentage
        # For cosine distance: similarity = 1 - distance
        distance = results['distances'][0][i]
        similarity = (1 - distance) * 100

        formatted_results.append({
            "chunk_id": results['ids'][0][i],
            "text": results['documents'][0][i],
            "similarity": round(similarity, 1),
            "metadata": results['metadatas'][0][i]
        })

    return {
        "results": formatted_results,
        "query": request.query,
        "explanation": "We found these chunks by calculating which stored vectors are closest to your query's vector - no keyword matching involved."
    }


@app.post("/api/ask")
async def ask_rag(request: AskRequest):
    """
    Full RAG pipeline: retrieve relevant chunks and generate an answer.
    Streams the response for better UX.
    """
    if collection.count() == 0:
        return StreamingResponse(
            iter([json.dumps({
                "error": "No documents uploaded yet. Upload some documents first."
            })]),
            media_type="application/json"
        )

    # Retrieve relevant chunks
    query_embedding = get_embedding(request.query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(request.top_k, collection.count())
    )

    # Format context from retrieved chunks
    context_parts = []
    retrieved_chunks = []

    for i in range(len(results['ids'][0])):
        distance = results['distances'][0][i]
        similarity = (1 - distance) * 100
        chunk_text = results['documents'][0][i]
        metadata = results['metadatas'][0][i]

        context_parts.append(f"[Chunk {i+1} from {metadata['filename']}]:\n{chunk_text}")
        retrieved_chunks.append({
            "chunk_id": results['ids'][0][i],
            "text": chunk_text,
            "similarity": round(similarity, 1),
            "metadata": metadata
        })

    context = "\n\n".join(context_parts)

    # Create the RAG prompt
    system_prompt = """You are a helpful assistant that answers questions based on the provided context.

IMPORTANT INSTRUCTIONS:
1. Only use information from the provided context chunks to answer the question.
2. If the context doesn't contain enough information, say so clearly.
3. Always cite which chunk(s) you used by referencing them as [Chunk 1], [Chunk 2], etc.
4. Be concise but thorough."""

    user_prompt = f"""Context from uploaded documents:

{context}

Question: {request.query}

Please answer the question using only the information from the context above. Cite the relevant chunk(s) in your answer."""

    async def generate():
        # First, yield the retrieved chunks
        yield json.dumps({
            "type": "chunks",
            "chunks": retrieved_chunks
        }) + "\n"

        # Then stream the LLM response
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield json.dumps({
                    "type": "token",
                    "content": chunk.choices[0].delta.content
                }) + "\n"

        # Signal completion
        yield json.dumps({
            "type": "done",
            "explanation": "The LLM received your question plus the retrieved chunks as context. It synthesised an answer, but the knowledge came from your documents."
        }) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
