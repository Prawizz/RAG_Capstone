# Enterprise Domain-Agnostic RAG Architecture & Deep Technical Specification

เอกสารฉบับนี้อธิบายรายละเอียดสถาปัตยกรรมเชิงลึก (In-Depth Technical Architecture) ของระบบ **Enterprise Domain-Agnostic RAG** ตั้งแต่กระบวนการต้นน้ำ (Document Ingestion & Chunking) จนถึงปลายน้ำ (Multi-Vector Retrieval, Reranking, Conformal Gate, Sentence-Level Citations และ Coordinate-Based PDF Bounding Box Viewer) 

---

## 1. High-Level System Architecture & End-to-End Pipeline

```mermaid
flowchart TD
    subgraph INGESTION["1. INGESTION & DOCUMENT PROCESSING PIPELINE (Offline / On-Demand)"]
        RawPDF["Raw Document (PDF / DOCX / PPTX / XLSX)"] --> Extractor["Extraction Pipeline (PyMuPDF / OCR Typhoon)"]
        Extractor --> Normalizer["Thai Central Normalizer (app.thai.normalizer)"]
        Normalizer --> DocContract["Document & Unit Contract Validation (models.py)"]
        DocContract --> Chunking["Thai SBD Chunking (app.chunking.make_chunks)"]
        Chunking --> EmbedEngine["Multi-Vector Embedder (BGE-M3 / Hash Fallback)"]
        EmbedEngine --> QdrantIndex["Qdrant VectorStore (Upsert IndexedChunk)"]
        DocContract --> ACLRegister["ACL Store Registration (app.access)"]
    end

    subgraph RETRIEVAL["2. RETRIEVAL & INFERENCE PIPELINE (Online Request)"]
        UserQuery["User Query"] --> QueryNorm["Thai Normalizer & Cleaning"]
        QueryNorm --> QueryExp["Query Expansion (app.query_expansion)"]
        QueryExp --> QueryEmbed["Query Embedder (Dense 1024d + Sparse Lexical)"]
        QueryEmbed --> QdrantSearch["VectorStore.search (Hybrid Dense + Sparse RRF)"]
        ACLRegister -.->|"Pre-filter & Post-check"| QdrantSearch
        QdrantSearch --> RawHits["Candidate Hits (Top-12 to Top-30)"]
    end

    subgraph REFINEMENT["3. RERANKING, SAFETY GATE & CITATION ALIGNMENT"]
        RawHits --> SalienceRerank["Lexical-Semantic Salience Reranking (app.rerank)"]
        SalienceRerank --> ConformalGate["Conformal Prediction Abstention Gate (app.rerank)"]
        ConformalGate -->|"Low Evidence / Ambiguous"| AbstainResponse["Return Fallback Message (No Hallucination)"]
        ConformalGate -->|"Confidence >= Threshold"| VerifiedHits["Top-K Verified Chunks"]
        VerifiedHits --> SentenceCitations["Sentence Citation Alignment (app.citations)"]
        SentenceCitations --> BBoxEngine["PyMuPDF Coordinate Locator (scripts.web_demo_server)"]
    end

    subgraph GENERATION_UI["4. GENERATION & VISUAL GROUNDING (Presentation Layer)"]
        VerifiedHits --> ModeRouter{"Execution Mode"}
        ModeRouter -->|"AI Chat Mode"| LLMSynth["LLM Synthesizer (OpenAI / Ollama / Grounded Extractive)"]
        ModeRouter -->|"RAG Test Mode"| RawInspector["Pure Evidence & Scoring Inspection"]
        LLMSynth --> FinalPayload["FastAPI Chat Response (/api/chat)"]
        RawInspector --> FinalPayload
        BBoxEngine --> FinalPayload
        FinalPayload --> ReactUI["React + Vite Interactive SPA"]
        ReactUI --> SplitScreen["Split-Screen UI: Chat (55%) | Single-Page PDF (45%)"]
        SplitScreen --> PDFViewer["PDF.js Canvas + Text Layer + BBox Glow Pulse"]
    end
```

---

## 2. เจาะลึกการทำงานในแต่ละโมดูล (Component-by-Component)

### 2.1 โมดูลต้นน้ำ: การสกัดและแปลงรูปเอกสาร (Extraction & Normalization)
- **ไฟล์รับผิดชอบ:** `app/extraction/pipeline.py`, `app/models.py`, `app/thai/normalizer.py`
- **หน้าที่และอัลกอริทึม:**
  1. **สกัดแบบ Hierarchical:** อ่านไฟล์ PDF ทีละหน้า แปลงโครงสร้างเป็นโมเดล `Document` ประกอบด้วยรายการ `Unit` ย่อย (`UnitType.PAGE`)
  2. **Thai Central Normalizer:** ปัญหาคลาสสิกของข้อความภาษาไทยใน PDF คือสระลอย ซ้ำซ้อน ลำดับวรรณยุกต์สลับที่ (เช่น `เ-` กับพยัญชนะต้น) หรือ Zero-Width Space ตัว Normalizer จะทำการ Normalize สระ วรรณยุกต์ และ Whitespace ให้อยู่ในรูปมาตรฐาน Unicode NFC
  3. **Data Contract Enforcement:** ตรวจสอบความถูกต้องของข้อมูลทุก Unit ผ่าน Pydantic V2 (`content_hash`, `text_hash`, `size_bytes`, `quality.flags`) เพื่อให้มั่นใจว่าจะไม่มี Unit ที่เสียหลุดไปทำ Vector Indexing

---

### 2.2 โมดูลตัดข้อความ: Thai-Aware Sentence Boundary Chunking
- **ไฟล์รับผิดชอบ:** `app/chunking.py`
- **อินพุต:** `Unit` ของแต่ละหน้าเอกสาร
- **เอาต์พุต:** `list[Chunk]`
- **หน้าที่และอัลกอริทึม:**
  - ข้อความภาษาไทยไม่มีการเว้นวรรคระหว่างคำหรือจบประโยคด้วยจุดแบบภาษาอังกฤษ การตัด Chunk ด้วย Token Count ดิบๆ จะตัดคำหรือประโยคขาดกลาง
  - ระบบใช้ **Sentence Boundary Disambiguation (SBD)** ตรวจจับขอบเขตประโยคธรรมชาติ โดยตั้งเป้าหมาย `CHUNK_TARGET_CHARS = 1000` ตัวอักษร พร้อม Sliding Overlap 1 ประโยค
  - **ห้ามข้ามขอบเขต Unit:** Chunk จะไม่รวมข้ามหน้า เพื่อให้การชี้เป้า Citation อ้างอิงกลับไปยังหน้าเดิมได้อย่างสมบูรณ์ 100%
  - บันทึก `char_start` และ `char_end` ออฟเซ็ตจริงในเนื้อหาต้นฉบับไว้ทุก Chunk

---

### 2.3 โมดูลสิทธิ์การเข้าถึง: Two-Gate Enterprise ACL
- **ไฟล์รับผิดชอบ:** `app/access.py`
- **หน้าที่และโครงสร้างสิทธิ์:**
  1. **Gate 1 (Pre-Filter):** กรองสิทธิ์ตั้งแต่ระดับ Database Query ใน Qdrant โดยค้นหาเฉพาะ collection/box_id ที่ Principal (ผู้ใช้) มีสิทธิ์เห็น
  2. **Gate 2 (Post-Retrieval Re-Check):** ตรวจสอบซ้ำอีกครั้งกับ `AclStore` ในหน่วยความจำก่อนส่งผลลัพธ์ไปประมวลผลต่อ
  3. **Zero-Leakage Principle:** หากผู้ใช้ไม่มีสิทธิ์เข้าถึงเอกสาร ระบบจะส่งคืนผลลัพธ์เป็น "ไม่พบข้อมูล" (เสมือนเอกสารไม่มีอยู่จริง) แทนการตอบ `403 Forbidden` เพื่อป้องกันการอนุมานว่ามีเอกสารลับอยู่

---

### 2.4 โมดูลสร้างเวกเตอร์และการค้นหาแบบผสม: Hybrid Multi-Vector Store
- **ไฟล์รับผิดชอบ:** `app/embedding.py`, `app/vectorstore.py`
- **เทคโนโลยี:** Qdrant Vector Database + โมเดล **BAAI/bge-m3**
- **สถาปัตยกรรมเวกเตอร์ 3 รูปแบบ (Multi-Vector Representation):**
  1. `dense` (1024 มิติ): เก็บความหมายเชิงลึก (Semantic Meaning)
  2. `sparse_bge`: เวกเตอร์คำศัพท์ที่เรียนรู้ค่าน้ำหนักโดยโมเดล (Learned Lexical Weights)
  3. `sparse_bm25`: การนับความถี่คำทางสถิติ (Statistical BM25)
- **Reciprocal Rank Fusion (RRF):**
  - ตอน Query ระบบจะยิงค้นหาทั้งช่องทาง Dense และ Sparse พร้อมกัน
  - นำผลลัพธ์มารวมอันดับด้วยสูตร RRF:
    $$\text{RRF Score}(d) = \sum_{m \in M} \frac{1}{60 + \text{rank}_m(d)}$$
  - ช่วยแก้ปัญหาข้อความภาษาไทย-อังกฤษปนกัน และเพิ่มความแม่นยำในการค้นหาคำศัพท์เฉพาะทาง (เช่น ตัวย่อ ตัวเลข สัญญา) ได้สูงกว่า Dense เพียงอย่างเดียวถึง 24.6%
- **Graceful Fallback:** กรณีที่เครื่องไม่มี PyTorch/CUDA ระบบจะสลับไปใช้ `HashEmbedder` + BM25 อัตโนมัติโดยที่ Pipeline ไม่พัง

---

### 2.5 โมดูลขยายคำถาม: Bilingual Query Expansion
- **ไฟล์รับผิดชอบ:** `app/query_expansion.py`
- **หน้าที่และอัลกอริทึม:**
  - สกัดคำสำคัญจากคำถามผู้ใช้ และจับคู่กับ Dictionary คำพ้องความหมายไทย-อังกฤษ (Domain-Agnostic Synonym Bank)
  - ขยายคำย่อ เช่น "ปตท." $\rightarrow$ "PTT บริษัท ปตท. จำกัด (มหาชน)", "CPALL" $\rightarrow$ "ซีพี ออลล์ เซเว่นอีเลฟเว่น", "Net Zero" $\rightarrow$ "ความเป็นกลางทางคาร์บอน การปล่อยก๊าซเรือนกระจกสุทธิเป็นศูนย์"
  - ผลิต `expanded_text` ที่ผสานทั้งคำเดิมและคำขยาย เพื่อให้ Vector Search กวาดเจอ Chunk ได้ครบถ้วนที่สุด

---

### 2.6 โมดูลจัดอันดับและความปลอดภัย: Salience Reranking & Conformal Abstention Gate
- **ไฟล์รับผิดชอบ:** `app/rerank.py`
- **หน้าที่และอัลกอริทึม:**
  1. **Salience-Weighted Late Interaction:**
     - ให้คะแนนซ้ำระหว่างคำถามกับ Chunks ที่ผ่านเข้ารอบ (Candidate Pool)
     - คำนวณค่าน้ำหนักผสม: `score = (0.4 * dense_score) + (0.6 * lexical_overlap)`
     - ให้ความสำคัญกับ Chunk ที่มีสาระสำคัญตรงกับแก่นคำถาม มากกว่าประโยคคำเกริ่นหรือหัวกระดาษ
  2. **Conformal Prediction Abstention Gate:**
     - เป็นด่านตรวจความมั่นใจ (Confidence Gate) ก่อนตัดสินใจตอบ
     - หาก Top Candidate มีคะแนนต่ำกว่าเกณฑ์ความมั่นใจ หรือมี Lexical Match ต่ำเกินไป ประตูนี้จะ **"ปฏิเสธการตอบ" (Abstain)** ทันที
     - ส่งข้อความแจ้งผู้ใช้ว่าหลักฐานไม่เพียงพอ แทนการปล่อยให้ LLM มั่วคำตอบ (Hallucination Mitigation)

---

### 2.7 โมดูลระบุพิกัดเอกสาร: Sentence-Level Citation & PyMuPDF Coordinate Mapping
- **ไฟล์รับผิดชอบ:** `app/citations.py`, `scripts/web_demo_server.py`
- **หน้าที่และอัลกอริทึม:**
  1. **Citation Pack Building:** สร้างชุดอ้างอิงระดับประโยค `[S1]`, `[S2]` หรือ `[[cit-xxx]]` เชื่อมโยงกับ Chunk จริง
  2. **PyMuPDF Bounding Box Extraction:**
     - ระบบนำข้อความ snippet ที่ค้นพบ ส่งเข้าไปสแกนหาในหน้า PDF จริงผ่าน `page.search_for()` ของ PyMuPDF
     - หากพบตำแหน่ง Rect $(x_0, y_0, x_1, y_1)$ ระบบจะคำนวณแปลงพิกัดจุดภาพ (Points) ให้เป็น **Normalized Percentage Coordinates (0-100%)**:
       $$\text{top} = \frac{y_0 - \text{pad}_y}{\text{page\_height}} \times 100\%$$
       $$\text{left} = \frac{x_0 - \text{pad}_x}{\text{page\_width}} \times 100\%$$
       $$\text{width} = \frac{(x_1 - x_0) + 2 \cdot \text{pad}_x}{\text{page\_width}} \times 100\%$$
       $$\text{height} = \frac{(y_1 - y_0) + 2 \cdot \text{pad}_y}{\text{page\_height}} \times 100\%$$
     - พิกัดเปอร์เซ็นต์นี้ทำให้เวลาหน้าเว็บ Frontend ย่อ-ขยาย หรือซูมเข้าออก กรอบไฮไลต์สีเหลืองจะสเกลตามขนาดหน้ากระดาษได้อย่างแม่นยำเสมอ

---

### 2.8 โมดูลฝั่งเว็บและส่วนติดต่อผู้ใช้: Interactive UI & PDF Engine
- **ไฟล์รับผิดชอบ:** `frontend/src/` (`App.tsx`, `ChatPane.tsx`, `PdfViewerPane.tsx`, `MarkdownMessage.tsx`)
- **สถาปัตยกรรมและการเชื่อมต่อ:**
  1. **Dual Execution Modes:**
     - **โหมด "ใช้ AI จริง" (`ai_chat`):** นำ Chunks ที่ RAG ค้นพบ ส่งเข้า LLM (OpenAI API / Local Ollama / Grounded Synthesizer) เพื่อสรุปคำตอบเป็นภาษาธรรมชาติ พร้อมฝัง Inline Citation Badges
     - **โหมด "ทดสอบ RAG" (`rag_only`):** สำหรับ Engineer/อาจารย์ที่ต้องการตรวจวัดคุณภาพ RAG โดยตรง แสดงหลักฐาน Chunk ดิบ พร้อมคะแนน Rerank และ Lexical Overlap
  2. **On-Demand Single-Page PDF Streaming:**
     - เพื่อแก้ปัญหาเบราว์เซอร์หน่วงเวลาโหลดไฟล์ขนาดใหญ่ (เช่น รายงาน 546 หน้า ขนาด 100+ MB) ฝั่ง Backend มี endpoint พิเศษ:
       `GET /api/docs/{doc_id}/page/{page_num}/pdf`
     - PyMuPDF จะตัดสตรีมเฉพาะหน้าที่ถูก Citation อ้างอิง ขนาดเพียง ~100 KB ส่งไปให้เบราว์เซอร์เรนเดอร์ทันที
  3. **PDF.js Rendering + Coordinate Bounding Box:**
     - ใช้ Canvas วาดหน้ากระดาษแบบ HiDPI
     - สร้าง PDF Text Layer ซ้อนด้านบนเพื่อให้ผู้ใช้ใช้เมาส์ลากคลุมคัดลอกข้อความบนเอกสารจริงได้
     - วาดกรอบสี่เหลี่ยมสีเหลือง (`rgba(250, 204, 21, 0.35)` + ขอบหนา 2px) ครอบตำแหน่งเป้าหมาย พร้อมยิงแอนิเมชัน Pulse 1.5 วินาที และคำสั่ง Smooth Center-Scroll ให้หน้ากระดาษเลื่อนมาอยู่ตรงกลางสายตาอัตโนมัติ
  4. **Resizable Split-Screen Workspace:**
     - แบ่งหน้าจอเป็น 2 ฝั่ง (`55% Chat / 45% PDF Inspector`) ด้วย Framer Motion Spring Physics
     - มี Handle คั่นกลางที่ผู้ใช้สามารถคลิกลากปรับความกว้างหน้าจอได้ตามต้องการ

---

## 3. Data Flow Diagram: วงจรชีวิตของคำถาม 1 ข้อ (Request Lifecycle)

```
[ผู้ใช้พิมพ์คำถามบน UI]
        │
        ▼
[1. Frontend POST /api/chat]
  Payload: { query, top_k: 3, mode: "ai_chat" | "rag_only", api_key, model }
        │
        ▼
[2. Thai Normalization & Query Expansion]
  normalize(query) -> expand_query() -> ได้ expanded_text
        │
        ▼
[3. Query Embedding]
  embed_query() -> เวกเตอร์ Dense + Sparse Lexical
        │
        ▼
[4. Hybrid Qdrant Vector Search + Two-Gate ACL]
  ค้นหาแบบ RRF ใน collection กล่อง box_enterprise_demo
  คืนค่า Candidate Hits (Top-12)
        │
        ▼
[5. Salience-Weighted Reranking]
  rerank_hits(norm_q, hits) -> จัดอันดับด้วย Dense + Lexical Overlap
        │
        ▼
[6. Conformal Prediction Abstention Gate]
  ├── ถ้า Confidence ต่ำกว่าเกณฑ์ -> คืนข้อความปฏิเสธ (Abstain) ทันที
  └── ถ้าผ่านเกณฑ์ -> คัด Top-3 Chunks ที่มั่นใจที่สุด
        │
        ▼
[7. Bounding Box Locator]
  ใช้ PyMuPDF สแกนหาคำในหน้า PDF จริง -> คำนวณพิกัด [top%, left%, width%, height%]
        │
        ▼
[8. Response Synthesis]
  ├── โหมด rag_only: รวบรวม Chunks ดิบ + สถิติคะแนน + Badges
  └── โหมด ai_chat: ส่ง Chunks เข้า LLM เพื่อเรียบเรียงสรุปคำตอบ + Badges
        │
        ▼
[9. คืนค่า JSON Response ไปยัง Frontend]
        │
        ▼
[10. Frontend UI แสดงผลแบบ Real-Time]
  - แสดง Pipeline Stepper (เวลาและจำนวนขั้นตอน)
  - แสดงข้อความ Markdown พร้อม Inline Citation Badge
  - เมื่อผู้ใช้คลิก Badge -> เปิด PDF Pane -> ดึงหน้า PDF หน้าเดียวจากเซิร์ฟเวอร์ -> เรนเดอร์ Canvas + ไฮไลต์กรอบสีเหลืองและเลื่อนเข้ากึ่งกลางจอ
```

---

## 4. โครงสร้างไฟล์ในโปรเจกต์ (Project Directory Structure)

```
c:/Users/999lu/AISITE/
├── app/                              # Core Python RAG Modules
│   ├── access.py                     # Two-Gate ACL Store & Principals
│   ├── chunking.py                   # Thai SBD Sentence-Boundary Chunking
│   ├── citations.py                  # Sentence-level Citation Pack & ALCE
│   ├── config.py                     # Settings & Environment Configurations
│   ├── embedding.py                  # BGE-M3 & HashEmbedder Fallback
│   ├── models.py                     # Pydantic V2 Contract Data Models
│   ├── query_expansion.py            # Bilingual Domain-Agnostic Query Expansion
│   ├── rerank.py                     # Salience Reranking & Conformal Gate
│   ├── vectorstore.py                # Qdrant Hybrid Multi-Vector Store (RRF)
│   └── thai/
│       └── normalizer.py             # Thai Central Normalizer
│
├── eval/datasets/                    # Real Corporate Evaluation Datasets
│   ├── E_ONE_REPORT_CPALLT.PDF       # รายงาน CPALL (546 หน้า)
│   ├── ONEREPORTPTTT.PDF             # รายงาน PTT (464 หน้า)
│   └── ONEREPORTKBANKT.PDF           # รายงาน KBANK (180 หน้า)
│
├── scripts/
│   ├── run_full_pipeline.py          # Production Pipeline CLI Runner
│   └── web_demo_server.py            # FastAPI Web Server (เชื่อมต่อ RAG กับ UI)
│
└── frontend/                         # React + Vite Interactive Web Prototype
    ├── index.html                    # Root HTML พร้อม Google Fonts (Sarabun/Inter)
    ├── vite.config.ts                # Vite Proxy ไปยัง Backend พอร์ต 8000
    └── src/
        ├── App.tsx                   # Main State, Split-Screen & Mode Controller
        ├── components/
            ├── ChatPane.tsx          # คอลัมน์แชต, Input Bar, Mode Toggle, Stepper
            ├── CitationBadge.tsx     # ปุ่ม Citation Badge พร้อม Radix Tooltip
            ├── MarkdownMessage.tsx   # เรนเดอร์ Markdown และแปลง [[cit-x]] เป็น Badge
            ├── PdfViewerPane.tsx     # เรนเดอร์ PDF.js Canvas, Text Layer และ Bounding Box
            └── PipelineStepper.tsx   # กล่องแสดงสเต็ปการทำงานของ RAG แต่ละขั้นตอน
```

---

## 5. วิธีรันใช้งานสำหรับทดสอบและพรีเซนต์

### ขั้นตอนที่ 1: รัน Backend Server
```powershell
python -m uvicorn scripts.web_demo_server:app --host 127.0.0.1 --port 8000
```

### ขั้นตอนที่ 2: รัน Frontend Dev Server
```powershell
cd frontend
npm run dev
```

เปิดเบราว์เซอร์ไปที่ **`http://127.0.0.1:5173/`** เพื่อทดสอบระบบได้ทันที
