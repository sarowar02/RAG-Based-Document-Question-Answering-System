from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import shutil
import os

from dotenv import load_dotenv

from app.rag import (
    extract_pdf_text,
    split_text,
    create_vector_store,
    ask_pdf
)

load_dotenv()

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "app/uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


# Request model
class QuestionRequest(BaseModel):
    question: str


# Upload PDF endpoint
@app.post("/upload")
async def upload_pdf(
    pdf: UploadFile = File(...)
):
    file_path = f"{UPLOAD_DIR}/{pdf.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(
            pdf.file,
            buffer
        )

    text = extract_pdf_text(file_path)

    chunks = split_text(text)

    create_vector_store(chunks)

    return {
        "message": "PDF uploaded successfully"
    }


# Ask question endpoint
@app.post("/ask")
async def ask_question(
    request: QuestionRequest
):
    answer = ask_pdf(request.question)

    return {
        "answer": answer
    }