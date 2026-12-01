"""Chunking, embedding and retrieval helpers."""
import json
import os
import re

import boto3
import numpy as np

REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL_ID = os.getenv("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
LLM_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

bedrock = boto3.client("bedrock-runtime", region_name=REGION)


def chunk_pages(pages: list[str], size: int = 900, overlap: int = 150) -> list[dict]:
    """Split page text into overlapping chunks, remembering the page number."""
    chunks = []
    for page_no, text in enumerate(pages, start=1):
        text = re.sub(r"\s+", " ", text).strip()
        start = 0
        while start < len(text):
            piece = text[start : start + size]
            if piece:
                chunks.append({"page": page_no, "text": piece})
            start += size - overlap
    return chunks


def embed(text: str) -> list[float]:
    body = json.dumps({"inputText": text[:8000], "dimensions": 512, "normalize": True})
    resp = bedrock.invoke_model(modelId=EMBED_MODEL_ID, body=body)
    return json.loads(resp["body"].read())["embedding"]


def top_k(question_vec: list[float], chunks: list[dict], k: int = 4) -> list[dict]:
    matrix = np.array([c["embedding"] for c in chunks])
    scores = matrix @ np.array(question_vec)  # vectors are normalized
    best = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def answer(question: str, context: list[dict]) -> str:
    sources = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in context)
    system = (
        "You answer questions using ONLY the provided document excerpts. "
        "Cite page numbers like (p. 3). If the answer is not in the excerpts, say so."
    )
    resp = bedrock.converse(
        modelId=LLM_MODEL_ID,
        system=[{"text": system}],
        messages=[
            {
                "role": "user",
                "content": [{"text": f"Excerpts:\n{sources}\n\nQuestion: {question}"}],
            }
        ],
        inferenceConfig={"maxTokens": 700, "temperature": 0.2},
    )
    return resp["output"]["message"]["content"][0]["text"]
