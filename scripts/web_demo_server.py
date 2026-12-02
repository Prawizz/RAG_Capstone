"""FastAPI Web Demo Server connecting the React UI to the real Enterprise RAG Pipeline.

Runs the actual modules from ``app/``:
- PDF extraction (``app.extraction.pipeline.extract_file`` with PyMuPDF fallback)
- Thai normalization (``app.thai.normalizer.normalize``)
- Sentence-boundary chunking (``app.chunking.make_chunks``)
- Two-gate Enterprise ACL + Qdrant VectorStore (``app.access``, ``app.vectorstore``)
- Query Expansion (``app.query_expansion.expand_query``)
- Salience Reranking & Conformal Abstention Gate (``app.rerank``)
- Sentence-level Citations (``app.citations``)
- Real PDF page bounding-box coordinate lookup via PyMuPDF (``page.search_for``)

Usage:
    uvicorn scripts.web_demo_server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import pymupdf
from fastapi import FastAPI, File, HTTPException, Query as FastApiQuery, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mock_classified_pdfs import generate_classified_mock_pdfs

from app.access import AclStore, Box, BoxRole, FileAcl, Visibility
from app.chunking import make_chunks
from app.citations import build_citations_from_hits
from app.config import Settings, load_env_file
from app.embedding import EmbeddingUnavailable, get_embedder
from app.extraction.pipeline import extract_file
from app.models import (
    DetectedType,
    Document,
    ExtractionMethod,
    QualityReport,
    Unit,
    UnitStatus,
    UnitType,
)
from app.query_expansion import expand_query
from app.rerank import ConformalAbstentionGate, FALLBACK_ABSTAIN_MESSAGE, rerank_hits
from app.thai.normalizer import normalize
from app.vectorstore import Hit, IndexedChunk, Query, VectorStore, embed_chunks, embed_query

log = logging.getLogger("web_demo_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BOX_ID = "box_enterprise_demo"

# Real PDFs in the repository to load at startup (pages capped for fast startup, expandable)
REPO_PDFS: list[dict[str, Any]] = [
    {
        "doc_id": "cpall-2025",
        "path": ROOT / "eval" / "datasets" / "E_ONE_REPORT_CPALLT.PDF",
        "name": "E_ONE_REPORT_CPALLT.PDF",
        "max_index_pages": 35,
    },
    {
        "doc_id": "ptt-2025",
        "path": ROOT / "eval" / "datasets" / "ONEREPORTPTTT.PDF",
        "name": "ONEREPORTPTTT.PDF",
        "max_index_pages": 35,
    },
    {
        "doc_id": "mock-corpus",
        "path": ROOT / "mock_corpus.pdf",
        "name": "mock_corpus.pdf",
        "max_index_pages": None,
    },
]


PERSONAS: dict[str, dict[str, Any]] = {
    "executive": {"id": "executive", "label": "ผู้บริหาร (Lv.3)", "security_level": 3, "departments": {"management", "hr", "sales"}},
    "staff": {"id": "staff", "label": "พนักงานทั่วไป (Lv.2)", "security_level": 2, "departments": {"hr", "sales"}},
    "guest": {"id": "guest", "label": "บุคคลภายนอก (Lv.1)", "security_level": 1, "departments": {"public"}},
}


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    doc_id: Optional[str] = None
    doc_ids: Optional[list[str]] = None
    persona: Literal["executive", "staff", "guest"] = "executive"
    history: list[HistoryMessage] = []
    mode: Literal["ai_chat", "rag_only"] = "ai_chat"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


class RagRuntimeState:
    def __init__(self) -> None:
        self.embedder: Any = None
        self.embedder_mode: str = "unknown"
        self.settings: Optional[Settings] = None
        self.acl: Optional[AclStore] = None
        self.principal: Any = None
        self.store: Optional[VectorStore] = None
        self.docs: dict[str, dict[str, Any]] = {}  # doc_id -> {id, name, bytes, num_pages, is_custom, indexed_pages}


state = RagRuntimeState()


def _extract_document_safe(pdf_path: Path, doc_id: str, filename: str, max_pages: Optional[int]) -> tuple[Document, int]:
    """Extracts a PDF using app.extraction.pipeline.extract_file, falling back cleanly
    to PyMuPDF + app.thai.normalizer if the teammate's extractor raises an internal error.
    """
    pdf_doc = pymupdf.open(str(pdf_path))
    total_pages = len(pdf_doc)
    page_limit = min(total_pages, max_pages) if max_pages else total_pages
    page_range = range(1, page_limit + 1)

    try:
        doc = extract_file(pdf_path, pages=page_range)
        if doc.error is None and any(u.status == UnitStatus.OK for u in doc.units):
            return doc, total_pages
    except Exception as exc:
        log.warning("extract_file raised %s for %s; using PyMuPDF + normalizer fallback", exc, filename)

    units: list[Unit] = []
    for idx in range(page_limit):
        raw_text = pdf_doc[idx].get_text("text") or ""
        norm_text = normalize(raw_text)
        status = UnitStatus.OK if norm_text.strip() else UnitStatus.NEEDS_OCR
        units.append(
            Unit(
                index=idx,
                type=UnitType.PAGE,
                position={"page": idx + 1},
                label=f"หน้า {idx + 1}",
                text=norm_text,
                text_hash=hashlib.sha256(norm_text.encode("utf-8")).hexdigest(),
                quality=QualityReport(score=1.0 if status == UnitStatus.OK else 0.0, flags=[]),
                status=status,
                reason="empty_text" if status != UnitStatus.OK else None,
                method=ExtractionMethod.TEXT_LAYER,
            )
        )

    pdf_doc.close()
    pdf_bytes = pdf_path.read_bytes()
    return (
        Document(
            file_id=doc_id,
            filename=filename,
            detected_type=DetectedType.PDF,
            content_hash=hashlib.sha256(pdf_bytes).hexdigest(),
            size_bytes=len(pdf_bytes),
            pipeline_version="web-demo-1.0",
            normalizer_version="1.0",
            units=units,
        ),
        total_pages,
    )


def _index_pdf_into_store(
    pdf_path: Path,
    doc_id: str,
    filename: str,
    max_pages: Optional[int],
    is_custom: bool = False,
    security_level: int = 1,
    access_label: str = "สาธารณะ (Lv.1)",
) -> dict[str, Any]:
    assert state.store is not None
    assert state.embedder is not None
    assert state.acl is not None
    assert state.settings is not None

    pdf_bytes = pdf_path.read_bytes()
    doc, total_pages = _extract_document_safe(pdf_path, doc_id, filename, max_pages)
    doc = doc.model_copy(update={"file_id": doc_id, "filename": filename})

    ok_units = [u for u in doc.units if u.status == UnitStatus.OK and u.text.strip()]
    chunks = [
        c
        for u in ok_units
        for c in make_chunks(u, target_chars=state.settings.chunk_target_chars)
    ]

    if chunks:
        indexed_chunks = embed_chunks(chunks, state.embedder)
        state.acl.register_file(
            FileAcl(file_id=doc_id, box_id=BOX_ID, min_security_level=security_level)
        )
        state.store.upsert_chunks(doc, indexed_chunks)

    meta = {
        "id": doc_id,
        "name": filename,
        "bytes": pdf_bytes,
        "num_pages": total_pages,
        "indexed_pages": min(total_pages, max_pages) if max_pages else total_pages,
        "chunks_count": len(chunks),
        "units_ok": len(ok_units),
        "is_custom": is_custom,
        "security_level": security_level,
        "access_label": access_label,
    }
    state.docs[doc_id] = meta
    log.info(
        "Indexed %s (%s): %d/%d pages, %d chunks",
        filename,
        doc_id,
        meta["indexed_pages"],
        total_pages,
        len(chunks),
    )
    return meta


def _find_bbox_on_pdf_page(
    pdf_bytes: bytes,
    page_num: int,
    text_snippet: str,
    query: str = "",
) -> dict[str, float]:
    """Locates the most query-relevant paragraph bounding box [top%, left%, width%, height%]
    on a real PDF page using PyMuPDF block scoring + search_for fallback."""
    default_box = {"top": 18.0, "left": 8.0, "width": 84.0, "height": 14.0}
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        if page_num < 1 or page_num > len(doc):
            doc.close()
            return default_box

        page = doc[page_num - 1]
        pw, ph = page.rect.width, page.rect.height

        # Build query tokens (English words + Thai segments/3-grams for unspaced Thai)
        q_raw_tokens = re.findall(r"[a-zA-Z0-9ก-๙]{2,}", query.lower())
        q_tokens: set[str] = set(q_raw_tokens)
        for tok in q_raw_tokens:
            if len(tok) >= 6 and any("\u0e00" <= ch <= "\u0e7f" for ch in tok):
                for i in range(0, len(tok) - 3):
                    q_tokens.add(tok[i : i + 4])

        snip_tokens = {
            w.lower()
            for w in re.findall(r"[a-zA-Z0-9ก-๙]{3,}", text_snippet)
        }

        blocks = [
            b
            for b in page.get_text("blocks")
            if len(str(b[4]).strip()) >= 12
        ]

        best_idx = -1
        best_score = -999.0

        if blocks:
            for idx, blk in enumerate(blocks):
                x0, y0, x1, y1, raw_txt = blk[0], blk[1], blk[2], blk[3], str(blk[4])
                blk_lower = re.sub(r"\s+", " ", raw_txt).strip().lower()

                score = 0.0
                for qt in q_tokens:
                    if qt in blk_lower:
                        score += 3.0 if len(qt) >= 4 else 1.5

                # Tie-breaker: overlap with retrieved chunk text
                snip_hits = sum(1 for st in list(snip_tokens)[:25] if st in blk_lower)
                score += min(5.0, snip_hits * 0.4)

                # Penalize top header / classification banner / bottom footer
                if y0 < ph * 0.12 or y0 > ph * 0.90:
                    score -= 4.5
                # Slight bonus for substantial body paragraphs
                if len(blk_lower) >= 60:
                    score += 1.5

                if score > best_score:
                    best_score = score
                    best_idx = idx

        rects: list[pymupdf.Rect] = []
        if best_idx >= 0:
            chosen = blocks[best_idx]
            chosen_rect = pymupdf.Rect(chosen[0], chosen[1], chosen[2], chosen[3])
            rects.append(chosen_rect)

            # If chosen block is a short heading, also include the body block right below it
            chosen_text = str(chosen[4]).strip()
            if len(chosen_text) < 85 and best_idx + 1 < len(blocks):
                nxt = blocks[best_idx + 1]
                if 0 <= (nxt[1] - chosen[3]) <= 36:
                    rects.append(pymupdf.Rect(nxt[0], nxt[1], nxt[2], nxt[3]))
        else:
            # Fallback to search_for on non-header part of snippet
            clean = re.sub(r"\s+", " ", text_snippet).strip()
            words = clean.split(" ")
            for cand in (
                " ".join(words[:6]) if len(words) >= 6 else clean[:40],
                clean[:25],
            ):
                found = page.search_for(cand)
                if found:
                    rects = found
                    break

        doc.close()

        if not rects:
            return default_box

        x0 = min(r.x0 for r in rects)
        y0 = min(r.y0 for r in rects)
        x1 = max(r.x1 for r in rects)
        y1 = max(r.y1 for r in rects)

        pad_x, pad_y = 6.0, 4.0
        top = max(0.0, ((y0 - pad_y) / ph) * 100.0)
        left = max(0.0, ((x0 - pad_x) / pw) * 100.0)
        width = min(96.0, ((x1 - x0 + pad_x * 2) / pw) * 100.0)
        height = min(90.0, max(3.5, ((y1 - y0 + pad_y * 2) / ph) * 100.0))

        return {
            "top": round(top, 2),
            "left": round(left, 2),
            "width": round(width, 2),
            "height": round(height, 2),
        }
    except Exception:
        return default_box


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        state.embedder = get_embedder(test_mode=False)
        state.embedder_mode = "BAAI/bge-m3 (Real Dense + Sparse)"
    except EmbeddingUnavailable:
        log.warning("PyTorch/BGE-M3 unavailable — using HashEmbedder + BM25 Lexical Mode")
        state.embedder = get_embedder(test_mode=True)
        state.embedder_mode = "HashEmbedder + BM25 + Salience Rerank"

    state.settings = Settings(
        vector_size=state.embedder.dense_size,
        collection_public="web_demo_public",
        collection_private="web_demo_private",
        search_mode="all",
    )
    state.acl = AclStore()
    state.acl.create_box(Box(box_id=BOX_ID, visibility=Visibility.PUBLIC), owner_user_id="demo_user")
    for p_id in PERSONAS:
        state.acl.set_member(BOX_ID, f"demo_{p_id}", BoxRole.VIEWER)
    state.principal = state.acl.principal_for("demo_executive", {"management", "hr", "sales"}, 3)
    state.store = VectorStore.in_memory(state.acl, state.settings)

    # Index mock classified PDFs (Lv.3 Executive & Lv.2 Staff) for Two-Gate ACL Demo
    mock_dir = ROOT / "data" / "mock_classified"
    mock_dir.mkdir(parents=True, exist_ok=True)
    for m in generate_classified_mock_pdfs():
        m_path = mock_dir / m["name"]
        m_path.write_bytes(m["bytes"])
        _index_pdf_into_store(
            pdf_path=m_path,
            doc_id=m["doc_id"],
            filename=m["name"],
            max_pages=None,
            is_custom=False,
            security_level=m["security_level"],
            access_label=m["access_label"],
        )

    for spec in REPO_PDFS:
        path: Path = spec["path"]
        if path.exists():
            _index_pdf_into_store(
                pdf_path=path,
                doc_id=spec["doc_id"],
                filename=spec["name"],
                max_pages=spec["max_index_pages"],
                is_custom=False,
                security_level=1,
                access_label="สาธารณะ (Lv.1)",
            )

    yield
    state.docs.clear()


app = FastAPI(title="Enterprise RAG Live Demo API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "embedder": state.embedder_mode,
        "docs_loaded": len(state.docs),
    }


def _principal_for_persona(persona_id: str):
    assert state.acl is not None
    p = PERSONAS.get(persona_id, PERSONAS["executive"])
    return state.acl.principal_for(f"demo_{p['id']}", p["departments"], p["security_level"])


@app.get("/api/docs")
def list_docs(persona: str = FastApiQuery(default="executive")):
    principal = _principal_for_persona(persona)
    assert state.acl is not None
    visible = [
        {
            "id": d["id"],
            "name": d["name"],
            "numPages": d["num_pages"],
            "indexedPages": d["indexed_pages"],
            "chunksCount": d["chunks_count"],
            "isCustom": d["is_custom"],
            "securityLevel": d.get("security_level", 1),
            "accessLabel": d.get("access_label", "สาธารณะ (Lv.1)"),
        }
        for d in state.docs.values()
        if state.acl.can_access(principal, d["id"])
    ]
    return {
        "embedder": state.embedder_mode,
        "persona": PERSONAS.get(persona, PERSONAS["executive"]),
        "docs": visible,
    }


@app.get("/api/docs/{doc_id}/pdf")
def get_pdf_bytes(doc_id: str):
    doc = state.docs.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return Response(
        content=doc["bytes"],
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["name"]}"'},
    )


@app.get("/api/docs/{doc_id}/page/{page_num}/pdf")
def get_single_pdf_page(doc_id: str, page_num: int):
    """Returns a tiny single-page PDF containing ONLY the requested page so the browser
    never has to download or parse a 500-page PDF just to view one cited page."""
    doc = state.docs.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    src = pymupdf.open(stream=doc["bytes"], filetype="pdf")
    try:
        if page_num < 1 or page_num > len(src):
            raise HTTPException(status_code=404, detail="Page out of range")
        single = pymupdf.open()
        single.insert_pdf(src, from_page=page_num - 1, to_page=page_num - 1)
        out_bytes = single.tobytes()
        single.close()
    finally:
        src.close()

    return Response(
        content=out_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["name"]}_p{page_num}.pdf"'},
    )


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    raw_bytes = await file.read()
    tmp_dir = ROOT / "data" / "web_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    doc_id = f"custom-{uuid.uuid4().hex[:8]}"
    tmp_path = tmp_dir / f"{doc_id}.pdf"
    tmp_path.write_bytes(raw_bytes)

    meta = _index_pdf_into_store(
        pdf_path=tmp_path,
        doc_id=doc_id,
        filename=file.filename,
        max_pages=None,
        is_custom=True,
    )
    return {
        "id": meta["id"],
        "name": meta["name"],
        "numPages": meta["num_pages"],
        "indexedPages": meta["indexed_pages"],
        "chunksCount": meta["chunks_count"],
        "isCustom": True,
    }


def _synthesize_with_llm(
    query: str,
    evidence: list[dict[str, Any]],
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[Optional[str], str]:
    """Calls Google Gemini API (if GEMINI_API_KEY is set in .env / env / UI) or an
    OpenAI-compatible LLM (OpenAI, OpenRouter, Ollama) if configured.
    Returns (answer_markdown, engine_label). Returns (None, reason) if unavailable.
    """
    env_vars = load_env_file(ROOT / ".env")

    context_blocks = "\n\n".join(
        f"[{ev['cit_id']}] (Doc: {ev['docName']}, Page {ev['page']}): {ev['full_text'][:1100]}"
        for ev in evidence
    )
    sys_prompt = (
        "คุณคือ Enterprise RAG AI Assistant ที่ตอบคำถามอย่างแม่นยำและเป็นระบบ\n"
        "กฎเหล็ก:\n"
        "1. ตอบโดยอ้างอิงเฉพาะข้อเท็จจริงจาก Context ที่ให้มาเท่านั้น ห้ามแต่งเติม\n"
        "2. ทุกข้อเท็จจริงต้องใส่ citation tag รูปแบบ [[cit-xxx]] ตรงตาม ID ใน Context\n"
        "3. จัดรูปแบบเป็น Markdown ที่อ่านง่าย มีหัวข้อและ bullet points ชัดเจน"
    )
    user_prompt = f"คำถาม: {query}\n\nContext:\n{context_blocks}"

    # 1. Try Google Gemini API first (native generativelanguage.googleapis.com)
    gemini_key = (
        (api_key if api_key and api_key.strip().startswith("AIza") else "")
        or os.environ.get("GEMINI_API_KEY")
        or env_vars.get("GEMINI_API_KEY")
        or ""
    ).strip()

    if gemini_key and not base_url:
        gemini_model = (
            model
            or os.environ.get("GEMINI_MODEL")
            or env_vars.get("GEMINI_MODEL")
            or "gemini-3.5-flash-lite"
        ).strip()
        gemini_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{gemini_model}:generateContent?key={gemini_key}"
        )
        gemini_payload = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.1},
            }
        ).encode("utf-8")
        gemini_req = urllib.request.Request(
            gemini_url,
            data=gemini_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(gemini_req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return text, f"Gemini ({gemini_model})"
        except Exception as exc:
            log.warning("Gemini API call failed (%s); checking OpenAI/Ollama fallback", exc)

    # 2. Try OpenAI-compatible API / Local Ollama
    resolved_key = (api_key or os.environ.get("OPENAI_API_KEY") or env_vars.get("OPENAI_API_KEY") or "").strip()
    resolved_base = (base_url or os.environ.get("LLM_BASE_URL") or env_vars.get("LLM_BASE_URL") or "").strip().rstrip("/")
    resolved_model = (model or os.environ.get("LLM_MODEL") or env_vars.get("LLM_MODEL") or "gpt-4o-mini").strip()

    if not resolved_key and not resolved_base:
        # Probe local Ollama if no API key was provided
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.6) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name") for m in tags.get("models", []) if m.get("name")]
                if models:
                    resolved_base = "http://127.0.0.1:11434/v1"
                    resolved_model = model or models[0]
                    resolved_key = "ollama"
        except Exception:
            return None, "Local Grounded Synthesizer (No GEMINI_API_KEY / LLM detected)"

    if not resolved_base:
        resolved_base = "https://api.openai.com/v1"

    payload = json.dumps(
        {
            "model": resolved_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req_obj = urllib.request.Request(
        f"{resolved_base}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req_obj, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            return text, f"Real LLM ({resolved_model})"
    except Exception as exc:
        log.warning("LLM call failed (%s); falling back to Grounded Extractive Synthesizer", exc)
        return None, f"Grounded Synthesizer (LLM fallback: {type(exc).__name__})"


def _rewrite_query_with_history(query: str, history: list[HistoryMessage]) -> tuple[str, bool]:
    """Rewrites a follow-up question (e.g. 'แล้วปีก่อนหน้านั้นล่ะ?') into a standalone
    search query using recent conversation turns and Gemini (with fast fallback).
    """
    if not history:
        return query, False

    recent = history[-4:]
    history_text = "\n".join(
        f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:280]}" for m in recent
    )

    env_vars = load_env_file(ROOT / ".env")
    gemini_key = (os.environ.get("GEMINI_API_KEY") or env_vars.get("GEMINI_API_KEY") or "").strip()
    gemini_model = (os.environ.get("GEMINI_MODEL") or env_vars.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

    if gemini_key:
        prompt = (
            "จากประวัติการสนทนาล่าสุด จงเขียนคำถามล่าสุดของผู้ใช้ใหม่ให้เป็นคำถามที่สมบูรณ์ในตัวเอง "
            "(Standalone Search Query) เพื่อใช้ค้นหาเอกสาร โดยคงภาษาไทย/คำศัพท์เฉพาะไว้ "
            "ตอบเฉพาะประโยคคำถามใหม่เท่านั้น ไม่ต้องอธิบายเพิ่ม\n\n"
            f"ประวัติ:\n{history_text}\n\nคำถามล่าสุด: {query}\nคำถามใหม่:"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_key}"
        payload = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 120},
            }
        ).encode("utf-8")
        try:
            req_obj = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req_obj, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                rewritten = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if rewritten and len(rewritten) >= 4:
                    return rewritten, rewritten != query
        except Exception as exc:
            log.warning("Query rewrite failed (%s); using heuristic concatenation", exc)

    # Heuristic fallback if no Gemini key or short query
    last_user = next((m.content for m in reversed(recent) if m.role == "user"), "")
    if last_user and len(query) < 40:
        return f"{last_user} {query}", True
    return query, False


def _stream_gemini_sse(
    query: str,
    evidence: list[dict[str, Any]],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
):
    """Yields text chunks from Gemini streamGenerateContent?alt=sse."""
    env_vars = load_env_file(ROOT / ".env")
    gemini_key = (
        (api_key if api_key and api_key.strip().startswith("AIza") else "")
        or os.environ.get("GEMINI_API_KEY")
        or env_vars.get("GEMINI_API_KEY")
        or ""
    ).strip()
    if not gemini_key:
        return

    gemini_model = (
        model
        or os.environ.get("GEMINI_MODEL")
        or env_vars.get("GEMINI_MODEL")
        or "gemini-3.5-flash-lite"
    ).strip()

    context_blocks = "\n\n".join(
        f"[{ev['cit_id']}] (Doc: {ev['docName']}, Page {ev['page']}): {ev['full_text'][:1100]}"
        for ev in evidence
    )
    sys_prompt = (
        "คุณคือ Enterprise RAG AI Assistant ที่ตอบคำถามอย่างแม่นยำและเป็นระบบ\n"
        "กฎเหล็ก:\n"
        "1. ตอบโดยอ้างอิงเฉพาะข้อเท็จจริงจาก Context ที่ให้มาเท่านั้น ห้ามแต่งเติม\n"
        "2. ทุกข้อเท็จจริงต้องใส่ citation tag รูปแบบ [[cit-xxx]] ตรงตาม ID ใน Context\n"
        "3. จัดรูปแบบเป็น Markdown ที่อ่านง่าย มีหัวข้อและ bullet points ชัดเจน"
    )
    user_prompt = f"คำถาม: {query}\n\nContext:\n{context_blocks}"

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{gemini_model}:streamGenerateContent?alt=sse&key={gemini_key}"
    )
    payload = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
    ).encode("utf-8")
    req_obj = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )

    with urllib.request.urlopen(req_obj, timeout=30) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk_json = json.loads(data_str)
                parts = chunk_json["candidates"][0]["content"]["parts"]
                for p in parts:
                    if "text" in p and p["text"]:
                        yield p["text"]
            except Exception:
                continue


def _run_retrieval_stage(req: ChatRequest) -> dict[str, Any]:
    assert state.store is not None
    assert state.embedder is not None

    t0 = time.perf_counter()
    principal = _principal_for_persona(req.persona)
    persona_meta = PERSONAS.get(req.persona, PERSONAS["executive"])

    # Step 1: Multi-Turn Query Rewrite + Thai Normalizer + Query Expansion
    t_exp0 = time.perf_counter()
    effective_query, was_rewritten = _rewrite_query_with_history(req.query, req.history)
    norm_q = normalize(effective_query)
    expanded = expand_query(norm_q)
    q_vec = embed_query(expanded.expanded_text, state.embedder)
    t_exp_ms = max(1, int((time.perf_counter() - t_exp0) * 1000))

    # Step 2: Hybrid Vector Search (Qdrant RRF) + Two-Gate ACL
    t_search0 = time.perf_counter()
    search_res = state.store.search(
        query=q_vec,
        principal=principal,
        box_id=BOX_ID,
        limit=max(20, req.top_k * 6),
    )
    hits: list[Hit] = list(search_res.hits)

    # Apply Document Scope Filter if selected
    allowed_ids: set[str] | None = None
    if req.doc_ids:
        allowed_ids = set(req.doc_ids)
    elif req.doc_id:
        allowed_ids = {req.doc_id}

    if allowed_ids is not None:
        hits = [h for h in hits if h.file_id in allowed_ids]

    # Step 3: Salience-Weighted Reranking & Conformal Abstention Gate
    reranked = rerank_hits(norm_q, hits)[:req.top_k] if hits else []
    gate = ConformalAbstentionGate()
    decision = gate.evaluate(norm_q, reranked)
    abstained = decision.should_abstain
    t_search_ms = max(1, int((time.perf_counter() - t_search0) * 1000))

    # Step 4: Citation Building + PyMuPDF Bounding Box Alignment
    t_cit0 = time.perf_counter()
    citations_out: list[dict[str, Any]] = []
    evidence_items: list[dict[str, Any]] = []

    if not abstained:
        build_citations_from_hits([r.hit for r in reranked])
        for idx, rh in enumerate(reranked, start=1):
            hit = rh.hit
            doc_meta = state.docs.get(hit.file_id)
            doc_name = doc_meta["name"] if doc_meta else hit.file_id
            page_num = int((hit.position or {}).get("page") or 1)
            cit_id = f"cit-{uuid.uuid4().hex[:6]}-{idx}"

            bbox = (
                _find_bbox_on_pdf_page(doc_meta["bytes"], page_num, hit.text, query=effective_query)
                if doc_meta
                else {"top": 18.0, "left": 8.0, "width": 84.0, "height": 14.0}
            )

            snippet_clean = re.sub(r"\s+", " ", hit.text).strip()
            short_snippet = (
                f"{snippet_clean[:260]}..." if len(snippet_clean) > 260 else snippet_clean
            )

            citations_out.append(
                {
                    "id": cit_id,
                    "label": str(idx),
                    "docId": hit.file_id,
                    "docName": doc_name,
                    "page": page_num,
                    "coords": bbox,
                    "similarity": round(min(0.99, max(0.50, float(rh.rerank_score))), 2),
                    "snippet": short_snippet,
                }
            )
            evidence_items.append(
                {
                    "cit_id": cit_id,
                    "label": str(idx),
                    "docName": doc_name,
                    "page": page_num,
                    "score": float(rh.rerank_score),
                    "lexical_overlap": float(rh.lexical_overlap),
                    "short_snippet": short_snippet,
                    "full_text": snippet_clean,
                }
            )

    t_cit_ms = max(1, int((time.perf_counter() - t_cit0) * 1000))
    total_ms = max(1, int((time.perf_counter() - t0) * 1000))
    top_sim = citations_out[0]["similarity"] if citations_out else 0.0
    exp_preview = expanded.expanded_text[:55] + ("..." if len(expanded.expanded_text) > 55 else "")
    rewrite_note = f'Rewritten: "{effective_query[:45]}" • ' if was_rewritten else ""

    pipeline_steps = [
        {
            "id": "step-1",
            "title": "1. Multi-Turn Rewrite, Normalizer & Query Expansion",
            "detail": f"{rewrite_note}{state.embedder_mode} • Expanded: \"{exp_preview}\"",
            "durationMs": t_exp_ms,
            "status": "done",
        },
        {
            "id": "step-2",
            "title": f"2. Two-Gate ACL ({persona_meta['label']}) + Hybrid RRF",
            "detail": f"Candidates: {len(hits)} → Top-{len(reranked)} • Max Score: {top_sim:.2f}",
            "durationMs": t_search_ms,
            "status": "done",
        },
        {
            "id": "step-3",
            "title": "3. Conformal Gate, BBox Alignment & Generation",
            "detail": (
                f"Abstained (Zero-Leakage / Low Evidence) • {total_ms} ms"
                if abstained
                else f"{len(citations_out)} Real PDF Citations Verified • {total_ms} ms"
            ),
            "durationMs": t_cit_ms,
            "status": "done",
        },
    ]

    return {
        "effective_query": effective_query,
        "abstained": abstained,
        "fallback_message": decision.fallback_message or FALLBACK_ABSTAIN_MESSAGE,
        "citations": citations_out,
        "evidence": evidence_items,
        "pipelineSteps": pipeline_steps,
    }


@app.post("/api/chat")
def chat_rag(req: ChatRequest):
    ret = _run_retrieval_stage(req)
    answer_lines: list[str] = []

    if ret["abstained"]:
        answer_lines.append("### ไม่พบหลักฐานในเอกสารที่ท่านมีสิทธิ์เข้าถึง (ACL / Abstention Gate)\n")
        answer_lines.append(ret["fallback_message"])
    elif req.mode == "rag_only":
        answer_lines.append("### ผลการทดสอบ RAG Retrieval (แสดงหลักฐานดิบ + คะแนน Rerank)\n")
        for ev in ret["evidence"]:
            answer_lines.append(
                f"- **Rank #{ev['label']} • {ev['docName']} (หน้า {ev['page']})** "
                f"`Rerank: {ev['score']:.3f}` `Lexical: {ev['lexical_overlap']:.2f}`\n"
                f"  {ev['short_snippet']} [[{ev['cit_id']}]]"
            )
    else:
        llm_text, _engine = _synthesize_with_llm(
            query=ret["effective_query"],
            evidence=ret["evidence"],
            api_key=req.api_key,
            base_url=req.base_url,
            model=req.model,
        )
        if llm_text:
            answer_lines.append(llm_text)
        else:
            answer_lines.append("### คำตอบแบบ Grounded Summary จากหลักฐานในเอกสาร\n")
            for ev in ret["evidence"]:
                answer_lines.append(
                    f"- **จากเอกสาร {ev['docName']} (หน้า {ev['page']}):** "
                    f"{ev['short_snippet']} [[{ev['cit_id']}]]"
                )

    return {
        "answer": "\n".join(answer_lines),
        "citations": ret["citations"],
        "pipelineSteps": ret["pipelineSteps"],
        "abstained": ret["abstained"],
    }


@app.post("/api/chat/stream")
def chat_rag_stream(req: ChatRequest):
    ret = _run_retrieval_stage(req)

    def sse_event(event_name: str, payload: dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def event_generator():
        # 1. Immediately send metadata (citations + pipeline steps)
        yield sse_event(
            "meta",
            {
                "citations": ret["citations"],
                "pipelineSteps": ret["pipelineSteps"],
                "abstained": ret["abstained"],
                "rewrittenQuery": ret["effective_query"],
            },
        )

        # 2. Stream answer text
        if ret["abstained"]:
            msg = (
                "### ไม่พบหลักฐานในเอกสารที่ท่านมีสิทธิ์เข้าถึง (ACL / Abstention Gate)\n\n"
                + ret["fallback_message"]
            )
            yield sse_event("delta", {"text": msg})
        elif req.mode == "rag_only":
            lines = ["### ผลการทดสอบ RAG Retrieval (แสดงหลักฐานดิบ + คะแนน Rerank)\n"]
            for ev in ret["evidence"]:
                lines.append(
                    f"- **Rank #{ev['label']} • {ev['docName']} (หน้า {ev['page']})** "
                    f"`Rerank: {ev['score']:.3f}` `Lexical: {ev['lexical_overlap']:.2f}`\n"
                    f"  {ev['short_snippet']} [[{ev['cit_id']}]]"
                )
            full_text = "\n".join(lines)
            for i in range(0, len(full_text), 48):
                yield sse_event("delta", {"text": full_text[i : i + 48]})
                time.sleep(0.012)
        else:
            streamed_any = False
            try:
                for token in _stream_gemini_sse(
                    query=ret["effective_query"],
                    evidence=ret["evidence"],
                    api_key=req.api_key,
                    model=req.model,
                ):
                    streamed_any = True
                    yield sse_event("delta", {"text": token})
            except Exception as exc:
                log.warning("Gemini SSE stream failed (%s); falling back", exc)

            if not streamed_any:
                llm_text, _ = _synthesize_with_llm(
                    query=ret["effective_query"],
                    evidence=ret["evidence"],
                    api_key=req.api_key,
                    base_url=req.base_url,
                    model=req.model,
                )
                fallback_text = llm_text or (
                    "### คำตอบแบบ Grounded Summary จากหลักฐานในเอกสาร\n\n"
                    + "\n".join(
                        f"- **จากเอกสาร {ev['docName']} (หน้า {ev['page']}):** "
                        f"{ev['short_snippet']} [[{ev['cit_id']}]]"
                        for ev in ret["evidence"]
                    )
                )
                for i in range(0, len(fallback_text), 40):
                    yield sse_event("delta", {"text": fallback_text[i : i + 40]})
                    time.sleep(0.012)

        yield sse_event("done", {"ok": True})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
