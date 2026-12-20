"""
Modul Tools — fungsi aksi yang dipanggil router ketika intent membutuhkan
pengecekan data langsung (bukan retrieval semantik), yaitu status tiket.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MOCK_TICKETS_PATH = BASE_DIR / "data" / "mock_tickets.csv"


def _load_tickets() -> pd.DataFrame:
    if not MOCK_TICKETS_PATH.exists():
        raise FileNotFoundError(f"File data tiket tidak ditemukan: {MOCK_TICKETS_PATH}")
    return pd.read_csv(MOCK_TICKETS_PATH)


def get_ticket_status(ticket_id: str) -> str:
    """
    Mencari status tiket berdasarkan ticket_id pada data/mock_tickets.csv.
    Menangani kasus ticket_id kosong atau tidak ditemukan tanpa membuat API crash.
    """
    normalized_id = (ticket_id or "").strip().upper()
    if not normalized_id:
        return (
            "Nomor tiket belum disebutkan. "
            "Mohon sertakan ID tiket dengan format TICKET-XXXX (contoh: TICKET-0002)."
        )

    df = _load_tickets()
    df["_norm_id"] = df["ticket_id"].astype(str).str.strip().str.upper()
    matched = df[df["_norm_id"] == normalized_id]

    if matched.empty:
        return (
            f"Tiket dengan ID '{normalized_id}' tidak ditemukan di sistem kami. "
            "Mohon periksa kembali nomor tiket Anda (format: TICKET-XXXX) "
            "atau hubungi tim IT Helpdesk jika tiket baru saja dibuat."
        )

    row = matched.iloc[0]
    return (
        f"Status tiket {row['ticket_id']}:\n"
        f"- Karyawan: {row['employee_name']}\n"
        f"- Kategori: {row['category']}\n"
        f"- Subjek: {row['subject']}\n"
        f"- Status: {row['status']}\n"
        f"- Pembaruan terakhir: {row['last_update']}"
    )
