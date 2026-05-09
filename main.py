import os
import io
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import PyPDF2
from groq import Groq
from pydantic import BaseModel
import uuid

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use sentence-transformers directly for Nomic embeddings
# nomic-ai/nomic-embed-text-v1.5
class NomicEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __init__(self):
        # Using trust_remote_code=True for Nomic embeddings
        self.model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(input)
        return embeddings.tolist()

# Initialize ChromaDB Local Client
chroma_client = chromadb.PersistentClient(path="./chroma_db")
embed_fn = NomicEmbeddingFunction()

# Create or get collection
collection = chroma_client.get_or_create_collection(
    name="pdf_rag_collection",
    embedding_function=embed_fn
)

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return JSONResponse(status_code=400, content={"message": "Only PDF files are supported."})
    
    try:
        file_path = os.path.join("data", file.filename)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
            
        # Extract text
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        full_text = ""
        for page in pdf_reader.pages:
            if page.extract_text():
                full_text += page.extract_text() + "\n"
                
        # Chunk text
        chunks = chunk_text(full_text, chunk_size=200, overlap=30)
        
        # Store in ChromaDB
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": file.filename, "chunk_index": i} for i in range(len(chunks))]
        
        # Batch add to avoid limits if large
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            collection.add(
                documents=chunks[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size]
            )
            
        return {"message": "PDF uploaded, chunked, and ingested into ChromaDB.", "num_chunks": len(chunks)}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": str(e)})

@app.get("/db_state")
async def get_db_state():
    results = collection.get()
    docs = results.get("documents", [])
    metas = results.get("metadatas", [])
    ids = results.get("ids", [])
    
    chunks_data = []
    for i in range(len(docs)):
        chunks_data.append({
            "id": ids[i],
            "metadata": metas[i],
            "content": docs[i]
        })
        
    return {"total_chunks": len(docs), "chunks": chunks_data}

@app.post("/clear_db")
async def clear_db():
    global collection
    try:
        chroma_client.delete_collection(name="pdf_rag_collection")
        collection = chroma_client.create_collection(
            name="pdf_rag_collection",
            embedding_function=embed_fn
        )
        return {"message": "Database cleared successfully."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": str(e)})

class QueryRequest(BaseModel):
    query: str
    groq_api_key: str

@app.post("/query")
async def query_rag(request: QueryRequest):
    if not request.groq_api_key:
        return JSONResponse(status_code=400, content={"error": "Groq API key is required."})
        
    # 1. Retrieve from ChromaDB
    results = collection.query(
        query_texts=[request.query],
        n_results=3
    )
    
    docs = results.get("documents")
    retrieved_docs = docs[0] if docs and len(docs) > 0 else []
    
    metas = results.get("metadatas")
    retrieved_metas = metas[0] if metas and len(metas) > 0 else []
    
    context = "\n\n---\n\n".join(retrieved_docs)
    
    # 2. Query Groq
    try:
        client = Groq(api_key=request.groq_api_key)
        
        prompt = f"""You are a helpful AI assistant. Use the following pieces of retrieved context from a document to answer the question. If you don't know the answer, just say that you don't know. 

Context:
{context}

Question: {request.query}

Answer:"""

        # Using llama-3.2-1b-preview as requested "OpenGPT 1.20 billion" - Groq doesn't have an "OpenGPT 1.20 billion", but it has Llama 3.2 1B or Gemma 2 9B. We'll use llama-3.2-1b-preview.
        # Alternatively we can use llama3-8b-8192 if 1B is not available. Let's use llama-3.2-1b-preview.
        
        completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=1024,
        )
        answer = completion.choices[0].message.content
        
        return {
            "answer": answer,
            "retrieved_chunks": [
                {"content": doc, "metadata": meta} 
                for doc, meta in zip(retrieved_docs, retrieved_metas)
            ],
            "diagram_data": {
                "user_query": request.query,
                "retrieved_count": len(retrieved_docs)
            }
        }
        
    except Exception as e:
        print(f"Error querying Groq: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
