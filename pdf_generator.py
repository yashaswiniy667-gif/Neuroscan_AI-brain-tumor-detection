import os
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    HRFlowable,
)

from config import REPORTS_FOLDER, MEDICAL_DISCLAIMER


NAVY = colors.HexColor("#0A2540")
BLUE = colors.HexColor("#0B5ED7")
LIGHT_BLUE = colors.HexColor("#EFF6FF")
BORDER_BLUE = colors.HexColor("#BFDBFE")
SLATE = colors.HexColor("#475569")
DARK_TEXT = colors.HexColor("#0F172A")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#F59E0B")


def _format_class_label(class_name: str) -> str:
    mapping = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary Tumor",
    }
    return mapping.get(str(class_name).lower(), str(class_name))


def _draw_header_footer(canvas, doc, report_id: str):
    """Draw consistent medical report header/footer on every page."""
    canvas.saveState()
    width, height = A4

    # Top accent bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 18, width, 18, stroke=0, fill=1)

    # Footer line & text
    canvas.setStrokeColor(BORDER_BLUE)
    canvas.setLineWidth(0.75)
    canvas.line(40, 42, width - 40, 42)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawString(40, 28, f"NeuroScan AI | Report ID: {report_id}")
    canvas.drawRightString(width - 40, 28, f"Page {doc.page}")
    canvas.restoreState()


def generate_mri_pdf_report(prediction_record: dict) -> str:
    """
    Generate a professional medical PDF report for a prediction record.
    Saves the PDF inside reports/ and returns the file path.
    """
    os.makedirs(REPORTS_FOLDER, exist_ok=True)

    prediction_id = prediction_record.get("prediction_id", "unknown")
    report_id = f"NS-{prediction_id[:8].upper()}"
    filename = f"neuroscan_report_{prediction_id}.pdf"
    output_path = os.path.join(REPORTS_FOLDER, filename)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=56,
        title="NeuroScan AI - Brain MRI Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NSReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=NAVY,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "NSReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=BLUE,
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "NSSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "NSBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_TEXT,
    )
    disclaimer_style = ParagraphStyle(
        "NSDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=DARK_TEXT,
    )

    story = []

    # Header Block
    story.append(Paragraph("NEUROSCAN AI", title_style))
    story.append(Paragraph("BRAIN MRI ANALYSIS REPORT", subtitle_style))

    meta_table = Table(
        [
            [
                Paragraph(f"<b>Report ID:</b> {report_id}", body_style),
                Paragraph(f"<b>Report Generation Date:</b> {generated_at}", body_style),
            ]
        ],
        colWidths=[3.5 * inch, 3.5 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER_BLUE))

    # 1. Patient Information
    story.append(Paragraph("1. Patient Information", section_style))
    patient_rows = [
        ["Patient ID", str(prediction_record.get("patient_id", "N/A")),
         "Patient Name", str(prediction_record.get("patient_name", "N/A"))],
        ["Age", f"{prediction_record.get('age', 'N/A')} yrs",
         "Gender", str(prediction_record.get("gender", "N/A"))],
        ["Scan Date", str(prediction_record.get("scan_date", "N/A")),
         "Phone", str(prediction_record.get("phone") or "Not provided")],
    ]
    patient_table = Table(
        patient_rows,
        colWidths=[1.25 * inch, 2.25 * inch, 1.25 * inch, 2.25 * inch],
    )
    patient_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), DARK_TEXT),
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BLUE),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(patient_table)

    # 2. AI Analysis & MRI Quality Summary
    story.append(Paragraph("2. MRI Quality & AI Prediction Summary", section_style))
    pred_label = _format_class_label(prediction_record.get("predicted_class", ""))
    confidence = float(prediction_record.get("confidence", 0.0))
    quality_score = prediction_record.get("mri_quality_score", "N/A")
    quality_label = prediction_record.get("mri_quality_label", "N/A")

    summary_rows = [
        ["Predicted Tumor Category", pred_label,
         "Prediction Confidence", f"{confidence:.2f}%"],
        ["MRI Quality Score", f"{quality_score}/100",
         "MRI Quality Status", str(quality_label)],
    ]
    summary_table = Table(
        summary_rows,
        colWidths=[1.65 * inch, 1.85 * inch, 1.65 * inch, 1.85 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, 0), "Helvetica-Bold"),
                ("TEXTCOLOR", (1, 0), (1, 0), BLUE),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BLUE),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(summary_table)

    # 3. Class Probability Table
    story.append(Paragraph("3. Class Probability Distribution", section_style))
    probs = prediction_record.get("class_probabilities", {}) or {}
    prob_rows = [["Tumor Category", "Probability (%)"]]
    for cls_key in ["glioma", "meningioma", "notumor", "pituitary"]:
        val = float(probs.get(cls_key, 0.0))
        prob_rows.append([_format_class_label(cls_key), f"{val * 100:.2f}%"])

    prob_table = Table(prob_rows, colWidths=[3.5 * inch, 3.5 * inch])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BLUE]),
                ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(prob_table)

    # 4. Grad-CAM Visualization
    story.append(Paragraph("4. MRI & Grad-CAM Explainability Visualization", section_style))
    orig_path = prediction_record.get("image_path", "")
    grad_path = prediction_record.get("gradcam_image_path", "")

    img_cells = []
    cap_cells = []
    if orig_path and os.path.exists(orig_path):
        img_cells.append(RLImage(orig_path, width=2.4 * inch, height=2.4 * inch))
        cap_cells.append(Paragraph("<b>Original Brain MRI</b>", body_style))
    else:
        img_cells.append(Paragraph("Original MRI image not available", body_style))
        cap_cells.append(Paragraph("", body_style))

    if grad_path and os.path.exists(grad_path):
        img_cells.append(RLImage(grad_path, width=2.4 * inch, height=2.4 * inch))
        cap_cells.append(Paragraph("<b>Grad-CAM Attention Overlay</b>", body_style))
    else:
        img_cells.append(Paragraph("Grad-CAM image not available", body_style))
        cap_cells.append(Paragraph("", body_style))

    vis_table = Table([img_cells, cap_cells], colWidths=[3.5 * inch, 3.5 * inch])
    vis_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(vis_table)

    # 5. Clinical Notes
    story.append(Paragraph("5. Clinical Notes", section_style))
    notes = prediction_record.get("clinical_notes") or "No clinical notes recorded."
    notes_table = Table([[Paragraph(notes, body_style)]], colWidths=[7.0 * inch])
    notes_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(notes_table)
    story.append(Spacer(1, 12))

    # 6. Medical Disclaimer
    disclaimer_table = Table(
        [
            [
                Paragraph(
                    f"<b>MEDICAL DISCLAIMER:</b> {MEDICAL_DISCLAIMER}",
                    disclaimer_style,
                )
            ]
        ],
        colWidths=[7.0 * inch],
    )
    disclaimer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, WARN_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(disclaimer_table)

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_header_footer(c, d, report_id),
        onLaterPages=lambda c, d: _draw_header_footer(c, d, report_id),
    )
    return output_path
