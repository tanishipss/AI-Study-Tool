from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
import os, re
from typing import List, Optional
from datetime import datetime
import aiofiles

from auth import get_current_user
from rag_pipeline import get_store, semantic_compare_rag

router = APIRouter()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ─── Text Extraction ────────────────────────────────────────────────────────

def extract_text_from_pdf(filepath: str) -> str:
    try:
        import PyPDF2
        text = ""
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
        return text.strip()
    except Exception as e:
        return f"Error extracting PDF: {e}"

def extract_text_from_docx(filepath: str) -> str:
    try:
        from docx import Document
        doc = Document(filepath)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    except Exception as e:
        return f"Error extracting DOCX: {e}"

def extract_text(filepath: str, filename: str) -> str:
    ext = filename.lower().split(".")[-1]
    if ext == "pdf":
        return extract_text_from_pdf(filepath)
    elif ext == "docx":
        return extract_text_from_docx(filepath)
    elif ext in ["txt", "md"]:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""

# ─── In-memory session (email → docs list) ──────────────────────────────────

sessions = {}

def get_session_docs(email: str) -> Optional[List[dict]]:
    return sessions.get(email, {}).get("docs")

# ─── Routes ─────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    current_user: dict = Depends(get_current_user)
):
    if len(files) > 2:
        raise HTTPException(400, "Maximum 2 documents allowed")

    email = current_user["email"]
    user_dir = os.path.join(UPLOAD_DIR, email.replace("@", "_at_"))
    os.makedirs(user_dir, exist_ok=True)

    docs = []
    for idx, file in enumerate(files):
        ext = file.filename.lower().split(".")[-1]
        if ext not in ["pdf", "docx", "txt", "md"]:
            raise HTTPException(400, f"Unsupported file type: {ext}")

        filepath = os.path.join(user_dir, file.filename)
        async with aiofiles.open(filepath, "wb") as f:
            content = await file.read()
            await f.write(content)

        text = extract_text(filepath, file.filename)
        docs.append({
            "filename": file.filename,
            "filepath": filepath,
            "text": text,
            "word_count": len(text.split()),
            "size": len(content),
            "doc_index": idx,
        })

    # ── RAG: index all docs into ChromaDB ──
    store = get_store(email)
    rag_docs = [{"filename": d["filename"], "text": d["text"], "doc_index": d["doc_index"]} for d in docs]
    index_result = store.index_documents(rag_docs)

    result = {
        "documents": [
            {"filename": d["filename"], "word_count": d["word_count"], "size": d["size"]}
            for d in docs
        ],
        "rag": {
            "chunks_indexed": index_result["chunks"],
            "status": "indexed"
        }
    }

    # ── Semantic comparison (RAG-powered) if 2 docs ──
    if len(docs) == 2:
        result["comparison"] = semantic_compare_rag(
            docs[0]["text"], docs[1]["text"],
            docs[0]["filename"], docs[1]["filename"]
        )

    sessions[email] = {"docs": docs, "uploaded_at": datetime.utcnow().isoformat()}
    return result


@router.get("/session")
async def get_session(current_user: dict = Depends(get_current_user)):
    email = current_user["email"]
    if email not in sessions:
        return {"documents": [], "has_docs": False, "rag_ready": False}
    store = get_store(email)
    meta = store.get_metadata()
    docs_info = [{"filename": d["filename"], "word_count": d["word_count"]} for d in sessions[email]["docs"]]
    return {
        "documents": docs_info,
        "has_docs": True,
        "rag_ready": meta.get("total_chunks", 0) > 0,
        "chunks": meta.get("total_chunks", 0),
    }


@router.delete("/clear")
async def clear_session(current_user: dict = Depends(get_current_user)):
    email = current_user["email"]
    if email in sessions:
        del sessions[email]
    store = get_store(email)
    store.clear()
    return {"message": "Session and vector store cleared"}


@router.get("/rag-status")
async def rag_status(current_user: dict = Depends(get_current_user)):
    store = get_store(current_user["email"])
    meta = store.get_metadata()
    return {
        "indexed": meta.get("total_chunks", 0) > 0,
        "chunks": meta.get("total_chunks", 0),
        "documents": meta.get("doc_names", []),
    }
