# DocuAsk: ask your PDFs questions, answered on Amazon Bedrock

Built for **Off Campus by GrowthX and AWS**.

> **Off Campus code:** `64XBHC`

Upload a PDF, ask a question in plain language, and get an answer that cites the page it came from. The model only sees the passages retrieved from your document, so answers stay grounded.

## How it works

```mermaid
flowchart LR
    U[Browser] -->|PDF| API[FastAPI]
    API -->|store PDF + index| S3[(Amazon S3)]
    API -->|embed chunks| TE[Bedrock Titan Embeddings v2]
    U -->|question| API
    API -->|embed question| TE
    API -->|top 4 passages| LLM[Bedrock Converse API]
    LLM -->|answer + page citations| U
```

1. **Upload:** the PDF is saved to S3, split into overlapping chunks (with page numbers), and each chunk is embedded with Titan Text Embeddings v2.
2. **Index:** chunk text and vectors are saved to S3 as JSON, so the app survives restarts.
3. **Ask:** the question is embedded, the 4 closest chunks are found by cosine similarity, and Bedrock's Converse API writes an answer using only those chunks.

## AWS services used

| Service | Role |
|---|---|
| Amazon Bedrock (Titan Embeddings v2) | Turns text into vectors |
| Amazon Bedrock (Converse API, Nova Lite by default) | Writes the grounded answer |
| Amazon S3 | Stores PDFs and chunk indexes |
| IAM | Least-privilege access for the app |

## Run it locally

Prerequisites: Python 3.12, an AWS account, and Bedrock model access enabled for the two models in `.env.example` (Bedrock console > Model access).

```bash
git clone https://github.com/lakshaysharma0511/docuask-bedrock.git
cd docuask-bedrock
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then edit S3_BUCKET and region
aws configure               # or use an AWS profile / SSO
aws s3 mb s3://YOUR-BUCKET-NAME

uvicorn app.main:app --reload
```

Open http://localhost:8000.

### Docker

```bash
docker build -t docuask .
docker run -p 8000:8000 --env-file .env -v ~/.aws:/root/.aws:ro docuask
```

## Minimum IAM permissions

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": ["bedrock:InvokeModel", "bedrock:Converse"], "Resource": "*" },
    { "Effect": "Allow", "Action": ["s3:PutObject", "s3:GetObject"], "Resource": "arn:aws:s3:::YOUR-BUCKET-NAME/*" }
  ]
}
```

## Notes and limits

- Text PDFs only. Scanned PDFs need OCR (Amazon Textract is the natural next step).
- Some regions require a cross-region inference profile ID for Nova, for example `us.amazon.nova-lite-v1:0`. Set it in `BEDROCK_MODEL_ID`.
- Retrieval uses in-memory NumPy search, which is fine for single documents. For many documents, swap in Amazon OpenSearch Serverless or Bedrock Knowledge Bases.

## Roadmap

- Textract OCR for scanned documents
- Multi-document chat with Bedrock Knowledge Bases
- Deploy on AWS App Runner behind a custom domain

## Author

Lakshay Sharma ([@lakshaysharma0511](https://github.com/lakshaysharma0511))
