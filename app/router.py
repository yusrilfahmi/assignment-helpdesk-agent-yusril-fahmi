"""
Router — menentukan apakah query user butuh RAG ('faq'), tool call ('ticket_status'),
atau di luar cakupan ('unknown'), lalu mengarahkan ke komponen yang sesuai.
"""

import asyncio
import re
import time

from google.genai import types

from app.rag import LLM_MODEL, answer_from_knowledge_base, get_client
from app.tools import get_ticket_status

TICKET_ID_PATTERN = re.compile(r"\bTICKET[-\s]?(\d{1,6})\b", re.IGNORECASE)
TICKET_KEYWORD_PATTERN = re.compile(r"\b(status\s+tiket|cek\s+tiket|tiket\s+saya|ticket\s+status|ticket\s+id|nomor\s+tiket)\b", re.IGNORECASE)


def extract_ticket_id(query: str) -> str:
    """
    Mengekstrak ID tiket berformat 'TICKET-XXXX' dari teks query.
    Juga menormalisasi variasi spasi/huruf kecil (mis. 'ticket 42' -> 'TICKET-0042').
    """
    match = TICKET_ID_PATTERN.search(query or "")
    if not match:
        return ""
    digits = match.group(1)
    return f"TICKET-{digits.zfill(4)}"


def _detect_intent_sync(query: str) -> str:
    """
    Deteksi intent hybrid (rule cepat + fallback LLM):
    1. Jika terdapat pola TICKET-XXXX -> langsung 'ticket_status' (0 ms, tanpa token LLM).
    2. Jika ada kata kunci tiket eksplisit -> langsung 'ticket_status'.
    3. Selain itu -> klasifikasi menggunakan Gemini LLM ke salah satu:
       'faq', 'ticket_status', atau 'unknown'.
    """
    text = (query or "").strip()
    if not text:
        return "unknown"

    if TICKET_ID_PATTERN.search(text) or TICKET_KEYWORD_PATTERN.search(text):
        return "ticket_status"

    prompt = (
        "Klasifikasikan permintaan karyawan berikut ke dalam SATU kategori saja:\n"
        "- faq           : pertanyaan kebijakan, prosedur, akses, cuti, perangkat, onboarding, atau tools IT & HR internal\n"
        "- ticket_status : permintaan mengecek status atau perkembangan tiket dukungan IT\n"
        "- unknown       : pertanyaan di luar cakupan IT/HR perusahaan, obrolan acak, atau terlalu ambigu untuk ditangani\n\n"
        "Jawab HANYA dengan satu kata: faq, ticket_status, atau unknown.\n"
        f'Permintaan: "{text}"\n'
        "Kategori:"
    )

    client = get_client()
    for attempt in range(1, 4):
        try:
            resp = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=16,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            raw = re.sub(r"[^a-z_]", "", (resp.text or "").strip().lower())
            if raw in ("faq", "ticket_status", "unknown"):
                return raw
            if "ticket" in raw:
                return "ticket_status"
            if "faq" in raw:
                return "faq"
            return "unknown"
        except Exception as exc:
            if attempt < 3 and any(k in str(exc) for k in ("429", "RESOURCE_EXHAUSTED", "503", "500")):
                time.sleep(2 * attempt)
            else:
                raise
    return "unknown"


async def detect_intent(query: str) -> str:
    return await asyncio.to_thread(_detect_intent_sync, query)


async def handle_query(query: str) -> dict:
    """
    Fungsi utama yang dipanggil endpoint POST /ask.
    Mengembalikan dict sesuai kontrak AskResponse(status, intent, data).
    """
    intent = await detect_intent(query)

    if intent == "ticket_status":
        ticket_id = extract_ticket_id(query)
        data = get_ticket_status(ticket_id)
        return {"status": "success", "intent": "ticket_status", "data": data}

    if intent == "faq":
        data = await answer_from_knowledge_base(query)
        return {"status": "success", "intent": "faq", "data": data}

    return {
        "status": "error",
        "intent": "unknown",
        "data": (
            "Maaf, saya belum memahami permintaan Anda atau topik tersebut berada di luar cakupan "
            "IT & People Operations Helpdesk. Silakan tanyakan seputar kebijakan IT/HR perusahaan "
            "atau cek status tiket dengan format TICKET-XXXX."
        ),
    }
