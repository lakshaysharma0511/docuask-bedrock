"""DocuAsk: ask questions about a PDF, answered by Amazon Bedrock."""
import io
import json
import os
import uuid

import boto3
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
from app import rag  # noqa: E402  (after load_dotenv so env vars are set)

BUCKET = os.environ["S3_BUCKET"]
s3 = boto3.client("s3", region_name=rag.REGION)
app = FastAPI(title="DocuAsk")
_cache: dict[str, list[dict]] = {}  # doc_id -> chunks with embeddings


class Ask(BaseModel):
    doc_id: str
    question: str


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    data = await file.read()
    doc_id = uuid.uuid4().hex[:12]

    s3.put_object(Bucket=BUCKET, Key=f"docs/{doc_id}.pdf", Body=data)

    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    chunks = rag.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No readable text found. Scanned PDFs are not supported.")
    for c in chunks:
        c["embedding"] = rag.embed(c["text"])

    s3.put_object(Bucket=BUCKET, Key=f"index/{doc_id}.json", Body=json.dumps(chunks))
    _cache[doc_id] = chunks
    return {"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Ask):
    chunks = _cache.get(body.doc_id)
    if chunks is None:  # cold start: reload index from S3
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=f"index/{body.doc_id}.json")
        except s3.exceptions.NoSuchKey:
            raise HTTPException(404, "Document not found. Upload it again.")
        chunks = _cache[body.doc_id] = json.loads(obj["Body"].read())

    hits = rag.top_k(rag.embed(body.question), chunks)
    text = rag.answer(body.question, hits)
    return {
        "answer": text,
        "sources": [{"page": h["page"], "text": h["text"][:300], "score": round(h["score"], 3)} for h in hits],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
