# IT Helpdesk Assistant — End-to-End RAG & AI Agent API

**Peserta:** Yusril Fahmi  
**Program:** AI Engineering Bootcamp  
**Format Nama Repository GitHub:** `assignment-helpdesk-agent-yusril-fahmi`  
**Ringkasan:** Backend API berbasis **FastAPI** yang mengintegrasikan **RAG** (`gemini-embedding-001` + **FAISS**) dan **Tool Calling** (pengecekan status tiket dari `data/mock_tickets.csv`) melalui **Intent Router hybrid** (aturan regex + `gemini-2.5-flash`), dikelola dengan environment variables, dan siap dijalankan dalam container **Docker**.

> **Catatan Pembaruan Model:** Starter repository mencontohkan `text-embedding-004` (dan pola LLM Gemini lama). Saat pengujian (20 Desember 2026), model aktif yang tersedia & stabil digunakan adalah **`gemini-embedding-001`** (dimensi `3072`, L2-normalized) dan **`gemini-2.5-flash`**.

---

## 1. Problem Statement

- **Objective:** Membangun prototype asisten AI internal bagi tim **People & IT Operations** yang mampu menangani pertanyaan kebijakan repetitif sekaligus pengecekan data status tiket karyawan secara otomatis dalam satu endpoint API.
- **Dua Jenis Permintaan User:**
  1. **Informasi / Kebijakan (`intent: "faq"` → RAG):** contoh *"Berapa jatah cuti tahunan karyawan tetap?"*, *"VPN kantor lupa sandi, gimana cara resetnya?"*
  2. **Aksi / Data Spesifik (`intent: "ticket_status"` → Tool Call):** contoh *"Apa status tiket TICKET-0002 saya?"*, *"Tolong cek status tiket TICKET-9999"*
  *(Ditambah fallback **`"unknown"`** untuk query ambigu atau di luar cakupan IT/HR.)*
- **Batasan & Asumsi:**
  - Knowledge base (`data/it_helpdesk_knowledge_base.csv`, **31 entri FAQ, 6 kategori**) dan data tiket (`data/mock_tickets.csv`, **15 tiket**) tidak dimodifikasi.
  - Jawaban RAG wajib bersumber hanya dari *context* FAQ; jika tidak relevan (di bawah `SIMILARITY_THRESHOLD`), sistem menolak secara jujur.
  - API key dikelola via environment variable / `.env` lokal dan **tidak pernah** di-hardcode atau di-commit ke GitHub.

---

## 2. Desain Workflow & Kriteria Intent

```text
POST /ask {"query": "..."}
    │
    ▼
[Intent Router - app/router.py]
    ├── Pola TICKET-XXXX / kata kunci tiket? ──► intent = "ticket_status" (0 ms, tanpa token LLM)
    │                                                │
    │                                                ▼
    │                                     extract_ticket_id(query)
    │                                     get_ticket_status(ticket_id) [app/tools.py]
    │                                                │
    │                                                ▼
    │                                     {"status": "success", "intent": "ticket_status", "data": "..."}
    │
    └── Selain itu ──► Gemini LLM Router (temp=0.0, thinking_budget=0)
                           ├── "faq" ────────► answer_from_knowledge_base(query) [app/rag.py]
                           │                    ├─ embed query (gemini-embedding-001)
                           │                    ├─ FAISS IndexFlatL2 Top-3 + threshold check
                           │                    └─ Prompt (Persona/Task/Context/Format) -> gemini-2.5-flash
                           │                    └─ {"status": "success", "intent": "faq", "data": "..."}
                           └── "unknown" ────► {"status": "error", "intent": "unknown", "data": "..."}
```

**Kriteria pembeda intent:**
- **`ticket_status`:** mengandung pola `TICKET-\d+` (mendukung variasi spasi/huruf kecil seperti `ticket 2` → `TICKET-0002`) atau kata kunci eksplisit pengecekan tiket (`status tiket`, `cek tiket`, `tiket saya`, dll.).
- **`faq`:** pertanyaan seputar kebijakan, prosedur, cuti, akses/password, perangkat, onboarding, atau tools kerja internal.
- **`unknown`:** pertanyaan di luar cakupan IT/HR perusahaan atau terlalu ambigu.

---

## 3. Struktur Project

```text
it-helpdesk-assignment/
├── app/
│   ├── __init__.py
│   ├── main.py         # Entry point FastAPI (lifespan, /health, /ask, error handling)
│   ├── router.py       # Hybrid intent detection + extract_ticket_id + routing
│   ├── rag.py          # Embedding, FAISS IndexFlatL2 (startup cache), semantic search & LLM
│   └── tools.py        # Tool call get_ticket_status() dari mock_tickets.csv
├── data/
│   ├── it_helpdesk_knowledge_base.csv   # 31 FAQ, 6 kategori (read-only)
│   └── mock_tickets.csv                 # 15 tiket mock (read-only)
├── Dockerfile          # Image Python 3.11-slim dengan layer caching
├── .dockerignore       # Mengecualikan .env & cache dari image Docker
├── .env.example        # Template environment variable (tanpa key asli)
├── .gitignore          # Mengecualikan .env asli dari Git
├── requirements.txt
└── README.md
```

---

## 4. Cara Menjalankan

### A. Lokal (tanpa Docker)

```bash
pip install -r requirements.txt
cp .env.example .env    # Windows PowerShell: Copy-Item .env.example .env
# Isi GEMINI_API_KEY di dalam file .env
uvicorn app.main:app --reload
```

Akses dokumentasi interaktif Swagger UI di `http://localhost:8000/docs`.

### B. Menggunakan Docker

```bash
docker build -t it-helpdesk-assistant .
docker run --rm -p 8000:8000 --env-file .env it-helpdesk-assistant
```

### C. Contoh Request

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Apa status tiket TICKET-0002 saya?"}'
```

---

## 5. Hasil Pengujian End-to-End (6 Skenario + Health & Validasi)

Seluruh skenario dijalankan secara nyata melalui endpoint FastAPI `/ask` dan `/health` (FAISS index dibangun sekali saat startup: `index_ready: True, faq_count: 31`).

| Skenario | Query | HTTP | Intent (Harapan / Aktual) | Status JSON | Observasi & Hasil |
|---|---|---:|---|---|---|
| **Health** | `GET /health` | `200` | — | `ok` | `index_ready: True, faq_count: 31` |
| **Validasi** | `POST /ask {"query": "   "}` | `400` | — | error detail | Ditolak rapi: *"Field 'query' tidak boleh kosong."* |
| **S1 (RAG Direct)** | `Berapa jatah cuti tahunan karyawan tetap?` | `200` | `faq` / **`faq`** ✅ | `success` | Retrieval tepat `FAQ #1` (`cos=0,9227`). Menjawab *12 hari setelah masa kerja minimal 3 bulan `[FAQ #1]`*. |
| **S2 (RAG Paraphrase)** | `VPN kantor lupa sandi, gimana cara resetnya ya?` | `200` | `faq` / **`faq`** ✅ | `success` | Retrieval tepat `FAQ #8` (`cos=0,8801`). Menjawab prosedur reset mandiri via portal self-service IT `[FAQ #8]`. |
| **S3 (Tool Valid)** | `Apa status tiket TICKET-0002 saya?` | `200` | `ticket_status` / **`ticket_status`** ✅ | `success` | Latensi **12 ms** (0 token LLM). Mengembalikan: *Sari Dewi, Access, Permintaan akses Google Analytics, Diproses (2026-08-25)*. |
| **S4 (Tool Not Found)** | `Tolong cek status tiket TICKET-9999 dong` | `200` | `ticket_status` / **`ticket_status`** ✅ | `success` | Latensi **9 ms**. Tidak crash; mengembalikan pesan informatif bahwa `TICKET-9999` tidak ditemukan. |
| **S5 (Tool Tanpa ID)** | `Mau cek perkembangan tiket saya yang kemarin` | `200` | `ticket_status` / **`ticket_status`** ✅ | `success` | Latensi **5 ms**. Tidak crash; meminta user menyertakan format `TICKET-XXXX`. |
| **S6 (Out-of-Scope)** | `Siapa pemenang Piala Dunia dan buatkan resep nasi goreng enak?` | `200` | `unknown` / **`unknown`** ✅ | `error` | LLM router menolak dengan tepat tanpa halusinasi dan menjelaskan cakupan bantuan IT/HR. |

**Ringkasan:** **6/6 skenario routing & respons lulus (100%)**, seluruh jalur RAG grounded akurat, dan seluruh jalur tool call berjalan sub-20 ms tanpa memanggil LLM.

---

## 6. Keterbatasan Sistem & Rencana Pengembangan

1. **Data tiket masih statis (CSV):** pada produksi sebaiknya terhubung ke database / sistem tiket nyata (mis. Jira, Freshservice, ServiceNow) dengan autentikasi agar karyawan hanya bisa melihat tiket miliknya sendiri.
2. **Multi-intent query:** router saat ini menangani 1 intent per request (mis. jika user sekaligus bertanya kebijakan cuti *dan* cek tiket dalam satu kalimat, perlu dukungan *multi-tool calling*).
3. **Stateless (belum ada memori percakapan):** jika user mengirim `"status tiket saya?"` lalu membalas `"TICKET-0002"` di pesan berikutnya, konteks belum tersimpan.
4. **Latensi jalur RAG (~2–7 detik):** dipengaruhi round-trip embedding + generasi Gemini API; dapat dioptimalkan dengan caching query populer dan penyimpanan index FAISS persisten ke disk.
5. **Dependensi API eksternal:** gangguan/rate limit layanan AI ditangani dengan retry/backoff dan response `HTTP 502` / `503` yang rapi, namun tetap membutuhkan koneksi internet.
