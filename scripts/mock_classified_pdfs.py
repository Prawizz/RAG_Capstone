"""Generates realistic in-memory Thai+English classified mock PDFs using PyMuPDF
for demonstrating Two-Gate Enterprise ACL (Executive Lv.3 vs Staff Lv.2 vs Guest Lv.1).
"""

from __future__ import annotations

from pathlib import Path
import pymupdf

TAHOMA_PATH = Path(r"C:\Windows\Fonts\tahoma.ttf")


def _build_pdf_bytes(title: str, classification: str, sections: list[tuple[str, str]]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    font_file = str(TAHOMA_PATH) if TAHOMA_PATH.exists() else None
    font_name = "thai_tahoma" if font_file else "helv"

    if font_file:
        page.insert_font(fontname=font_name, fontfile=font_file)

    # Classification banner
    page.draw_rect(pymupdf.Rect(40, 32, 555, 58), color=(0.8, 0.15, 0.15), fill=(0.99, 0.94, 0.94))
    page.insert_text(
        pymupdf.Point(52, 49),
        classification,
        fontname=font_name,
        fontsize=10.5,
        color=(0.75, 0.1, 0.1),
    )

    # Document Title
    page.insert_text(
        pymupdf.Point(44, 92),
        title,
        fontname=font_name,
        fontsize=16,
        color=(0.06, 0.12, 0.25),
    )
    page.draw_line(pymupdf.Point(44, 104), pymupdf.Point(551, 104), color=(0.82, 0.85, 0.9), width=1)

    y = 130.0
    for heading, body in sections:
        page.insert_text(
            pymupdf.Point(44, y),
            heading,
            fontname=font_name,
            fontsize=12,
            color=(0.1, 0.22, 0.45),
        )
        y += 18
        rect = pymupdf.Rect(44, y, 551, y + 130)
        page.insert_textbox(
            rect,
            body,
            fontname=font_name,
            fontsize=10.5,
            color=(0.15, 0.2, 0.28),
            lineheight=1.45,
        )
        y += 120

    page.insert_text(
        pymupdf.Point(44, 810),
        "Enterprise Domain-Agnostic RAG • Two-Gate ACL Verification Document",
        fontname=font_name,
        fontsize=8.5,
        color=(0.5, 0.55, 0.62),
    )

    out = doc.tobytes()
    doc.close()
    return out


def generate_classified_mock_pdfs() -> list[dict]:
    exec_bytes = _build_pdf_bytes(
        title="Confidential Executive Strategy & M&A Plan 2026",
        classification="CONFIDENTIAL — EXECUTIVE ONLY (SECURITY LEVEL 3)",
        sections=[
            (
                "1. แผนควบรวมกิจการ (Project Phoenix M&A)",
                "คณะกรรมการบริหารอนุมัติงบประมาณลับสำหรับ Project Phoenix จำนวน 3,500 ล้านบาท เพื่อเข้าซื้อกิจการด้าน AI Logistics ในไตรมาส 4 ปี 2569 โดยตั้งเป้าลดต้นทุนซัพพลายเชนลง 18% ภายในปีแรกหลังการควบรวม",
            ),
            (
                "2. เป้าหมายกำไรสุทธิและเงินปันผลผู้บริหาร (Executive KPI)",
                "บริษัทตั้งเป้าหมาย EBITDA เติบโต 24% YoY ในปี 2569 และกำหนดเกณฑ์จ่ายโบนัสพิเศษระดับผู้บริหาร (C-Level) ที่อัตรา 8.5 เท่าของเงินเดือนพื้นฐาน หากสามารถปิดดีล Project Phoenix ได้ตามกำหนด",
            ),
        ],
    )

    hr_bytes = _build_pdf_bytes(
        title="Internal HR Compensation & WFH Policy 2026",
        classification="INTERNAL USE ONLY — STAFF & MANAGEMENT (SECURITY LEVEL 2)",
        sections=[
            (
                "1. สวัสดิการการทำงานแบบ Hybrid และค่าสนับสนุน WFH",
                "พนักงานประจำทุกคนได้รับสิทธิ์ทำงานแบบ Hybrid (เข้าสำนักงาน 3 วันต่อสัปดาห์) พร้อมเงินสนับสนุนค่าอินเทอร์เน็ตและอุปกรณ์ WFH Allowance จำนวน 2,500 บาทต่อเดือน เริ่มมีผลตั้งแต่มกราคม 2569",
            ),
            (
                "2. เกณฑ์การจ่ายโบนัสประจำปีและการปรับฐานเงินเดือน",
                "อัตราโบนัสประจำปีสำหรับพนักงานทั่วไปอยู่ในช่วง 2.5 ถึง 4.0 เดือน ขึ้นอยู่กับผลการประเมิน KPI รายบุคคล โดยจะประกาศผลการประเมินในวันที่ 15 ธันวาคม และจ่ายโบนัสพร้อมเงินเดือนงวดสุดท้ายของปี",
            ),
        ],
    )

    return [
        {
            "doc_id": "exec-secret-2026",
            "name": "Confidential_Executive_Strategy_2026.pdf",
            "bytes": exec_bytes,
            "security_level": 3,
            "access_label": "ลับเฉพาะผู้บริหาร (Lv.3)",
        },
        {
            "doc_id": "hr-internal-2026",
            "name": "Internal_HR_Compensation_2026.pdf",
            "bytes": hr_bytes,
            "security_level": 2,
            "access_label": "ภายในองค์กร (Lv.2)",
        },
    ]
