"""
Entry point aplikasi FastAPI — IT Helpdesk Assistant API.
Alur endpoint POST /ask:
  1. Validasi request query
  2. Router mendeteksi intent ('faq' / 'ticket_status' / 'unknown')
  3. Mengarahkan ke RAG (app/rag.py) atau tool call (app/tools.py)
  4. Mengembalikan response terstruktur (status, intent, data)
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.rag import build_index, is_index_ready
from app.router import handle_query

logger = logging.getLogger("it-helpdesk-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bangun index FAISS sekali saat startup agar request pertama lebih cepat."""
    try:
        _, count = build_index()
        logger.info("FAISS index siap dengan %d entri FAQ.", count)
    except Exception as exc:
        logger.warning("Index FAISS gagal dibangun saat startup (akan dicoba lazy-load): %s", exc)
    yield


app = FastAPI(
    title="IT Helpdesk Assistant API",
    description="Backend API End-to-End yang menggabungkan RAG (FAISS + Gemini) dan Tool Call (Cek Status Tiket) dengan Intent Routing.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Pertanyaan kebijakan IT/HR atau permintaan cek status tiket.")


class AskResponse(BaseModel):
    status: str
    intent: str
    data: str


@app.get("/health")
async def health():
    """Health check endpoint untuk memastikan service berjalan."""
    ready, count = is_index_ready()
    return {"status": "ok", "index_ready": ready, "faq_count": count}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Field 'query' tidak boleh kosong.")

    try:
        result = await handle_query(query)
        return AskResponse(**result)
    except RuntimeError as exc:
        logger.error("Runtime/config error saat memproses /ask: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Kesalahan layanan eksternal saat memproses /ask: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Terjadi gangguan saat memproses permintaan ke layanan AI. Silakan coba beberapa saat lagi.",
        ) from exc
