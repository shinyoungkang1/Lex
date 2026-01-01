"""
PDF Creator - Creates legal documents in PDF format.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from app.services.documents.docx_creator import LegalDocumentContent, DocumentSection

logger = logging.getLogger(__name__)


class PdfCreator:
    """Creates legal documents in PDF format."""

    def __init__(self):
        """Initialize the PDF creator."""
        self._setup_styles()

    def _setup_styles(self):
        """Setup PDF styles for legal documents."""
        self.styles = getSampleStyleSheet()

        # Title style
        self.styles.add(ParagraphStyle(
            name='LegalTitle',
            parent=self.styles['Heading1'],
            fontName='Times-Bold',
            fontSize=14,
            alignment=TA_CENTER,
            spaceAfter=12,
        ))

        # Heading style
        self.styles.add(ParagraphStyle(
            name='LegalHeading',
            parent=self.styles['Heading2'],
            fontName='Times-Bold',
            fontSize=12,
            spaceBefore=12,
            spaceAfter=6,
        ))

        # Subheading style
        self.styles.add(ParagraphStyle(
            name='LegalSubheading',
            parent=self.styles['Heading3'],
            fontName='Times-Bold',
            fontSize=11,
            spaceBefore=6,
            spaceAfter=3,
        ))

        # Body style (double-spaced)
        self.styles.add(ParagraphStyle(
            name='LegalBody',
            parent=self.styles['Normal'],
            fontName='Times-Roman',
            fontSize=12,
            leading=24,  # Double-spaced (12pt * 2)
            firstLineIndent=36,  # 0.5 inch
            alignment=TA_JUSTIFY,
        ))

        # Body style (single-spaced)
        self.styles.add(ParagraphStyle(
            name='LegalBodySingle',
            parent=self.styles['Normal'],
            fontName='Times-Roman',
            fontSize=12,
            leading=14,
            alignment=TA_JUSTIFY,
        ))

        # Caption style
        self.styles.add(ParagraphStyle(
            name='LegalCaption',
            parent=self.styles['Normal'],
            fontName='Times-Roman',
            fontSize=12,
            alignment=TA_CENTER,
            spaceBefore=0,
            spaceAfter=0,
        ))

        # Memo field style
        self.styles.add(ParagraphStyle(
            name='MemoField',
            parent=self.styles['Normal'],
            fontName='Times-Roman',
            fontSize=12,
            leftIndent=72,  # For tab effect
        ))

    def create_document(
        self,
        content: LegalDocumentContent,
        output_path: Optional[Path] = None,
    ) -> BytesIO:
        """Create a legal document in PDF format.

        Args:
            content: Document content
            output_path: Optional path to save file

        Returns:
            BytesIO buffer with PDF
        """
        buffer = BytesIO()

        # Create document
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=inch,
            leftMargin=inch,
            topMargin=inch,
            bottomMargin=inch,
        )

        # Build content based on document type
        story = []

        if content.document_type == "memo":
            story = self._create_memo(content)
        elif content.document_type == "brief":
            story = self._create_brief(content)
        elif content.document_type == "motion":
            story = self._create_motion(content)
        elif content.document_type == "letter":
            story = self._create_letter(content)
        elif content.document_type == "contract":
            story = self._create_contract(content)
        else:
            story = self._create_generic(content)

        # Build PDF
        doc.build(story)

        buffer.seek(0)

        # Optionally save to file
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(buffer.getvalue())
            buffer.seek(0)

        return buffer

    def _create_memo(self, content: LegalDocumentContent) -> List:
        """Create a legal memorandum."""
        story = []

        # Header
        story.append(Paragraph("LEGAL MEMORANDUM", self.styles['LegalTitle']))
        story.append(Spacer(1, 12))

        # Memo header fields
        header_data = []
        if content.recipient:
            header_data.append(["TO:", content.recipient])
        if content.author:
            header_data.append(["FROM:", content.author])
        header_data.append(["DATE:", content.date.strftime("%B %d, %Y")])
        if content.subject:
            header_data.append(["RE:", content.subject])
        if content.matter:
            header_data.append(["MATTER:", content.matter])

        if header_data:
            table = Table(header_data, colWidths=[1*inch, 5*inch])
            table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (0, -1), 'Times-Bold'),
                ('FONTNAME', (1, 0), (1, -1), 'Times-Roman'),
                ('FONTSIZE', (0, 0), (-1, -1), 12),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            story.append(table)

        # Divider
        story.append(Spacer(1, 12))
        story.append(Paragraph("_" * 70, self.styles['Normal']))
        story.append(Spacer(1, 12))

        # Sections
        for section in content.sections:
            story.extend(self._add_section(section))

        # Conclusion
        if content.conclusion:
            story.append(Spacer(1, 12))
            story.append(Paragraph("CONCLUSION", self.styles['LegalHeading']))
            story.append(Paragraph(content.conclusion, self.styles['LegalBody']))

        return story

    def _create_brief(self, content: LegalDocumentContent) -> List:
        """Create a legal brief."""
        story = []

        # Court header
        story.append(Paragraph(
            "IN THE UNITED STATES DISTRICT COURT",
            self.styles['LegalCaption']
        ))

        if content.metadata.get("court"):
            story.append(Paragraph(
                content.metadata["court"],
                self.styles['LegalCaption']
            ))

        story.append(Spacer(1, 24))

        # Case caption
        if content.metadata.get("plaintiff") and content.metadata.get("defendant"):
            story.extend(self._create_case_caption(
                content.metadata["plaintiff"],
                content.metadata["defendant"],
                content.metadata.get("case_number", "")
            ))

        story.append(Spacer(1, 24))

        # Title
        story.append(Paragraph(content.title.upper(), self.styles['LegalTitle']))
        story.append(Spacer(1, 24))

        # Sections with Roman numerals
        for i, section in enumerate(content.sections):
            story.extend(self._add_numbered_section(section, i + 1))

        # Conclusion
        if content.conclusion:
            story.append(Spacer(1, 12))
            story.append(Paragraph("CONCLUSION", self.styles['LegalHeading']))
            story.append(Paragraph(content.conclusion, self.styles['LegalBody']))

        # Signature block
        story.extend(self._create_signature_block(content.author))

        return story

    def _create_motion(self, content: LegalDocumentContent) -> List:
        """Create a motion document."""
        # Similar to brief
        return self._create_brief(content)

    def _create_letter(self, content: LegalDocumentContent) -> List:
        """Create a legal letter."""
        story = []

        # Letterhead
        story.append(Paragraph(
            "[LAW FIRM NAME]",
            self.styles['LegalTitle']
        ))
        story.append(Spacer(1, 24))

        # Date
        story.append(Paragraph(
            content.date.strftime("%B %d, %Y"),
            self.styles['Normal']
        ))
        story.append(Spacer(1, 12))

        # Recipient
        if content.recipient:
            story.append(Paragraph(content.recipient, self.styles['Normal']))
            story.append(Spacer(1, 12))

        # Subject
        if content.subject:
            story.append(Paragraph(
                f"<b>Re:</b> {content.subject}",
                self.styles['Normal']
            ))
            story.append(Spacer(1, 12))

        # Salutation
        story.append(Paragraph("Dear Sir or Madam:", self.styles['Normal']))
        story.append(Spacer(1, 12))

        # Body
        for section in content.sections:
            story.append(Paragraph(section.content, self.styles['LegalBodySingle']))
            story.append(Spacer(1, 12))

        # Closing
        story.append(Spacer(1, 12))
        story.append(Paragraph("Sincerely,", self.styles['Normal']))
        story.append(Spacer(1, 36))
        if content.author:
            story.append(Paragraph(content.author, self.styles['Normal']))

        return story

    def _create_contract(self, content: LegalDocumentContent) -> List:
        """Create a contract document."""
        story = []

        # Title
        story.append(Paragraph(content.title.upper(), self.styles['LegalTitle']))
        story.append(Spacer(1, 24))

        # Parties
        story.append(Paragraph(
            f"This Agreement is entered into as of <b>{content.date.strftime('%B %d, %Y')}</b> "
            "by and between the parties identified herein.",
            self.styles['LegalBodySingle']
        ))
        story.append(Spacer(1, 12))

        # Recitals
        if content.metadata.get("recitals"):
            story.append(Paragraph("RECITALS", self.styles['LegalHeading']))
            for recital in content.metadata["recitals"]:
                story.append(Paragraph(
                    f"<b>WHEREAS,</b> {recital}",
                    self.styles['LegalBodySingle']
                ))
            story.append(Spacer(1, 12))

        # Agreement
        story.append(Paragraph(
            "<b>NOW, THEREFORE,</b> in consideration of the mutual covenants and agreements "
            "set forth herein, the parties agree as follows:",
            self.styles['LegalBodySingle']
        ))
        story.append(Spacer(1, 12))

        # Articles
        for i, section in enumerate(content.sections):
            story.extend(self._create_contract_article(section, i + 1))

        # Signature page
        story.append(PageBreak())
        story.extend(self._create_contract_signatures())

        return story

    def _create_generic(self, content: LegalDocumentContent) -> List:
        """Create a generic legal document."""
        story = []

        # Title
        story.append(Paragraph(content.title.upper(), self.styles['LegalTitle']))
        story.append(Spacer(1, 12))

        # Date
        story.append(Paragraph(
            f"Date: {content.date.strftime('%B %d, %Y')}",
            self.styles['Normal']
        ))
        story.append(Spacer(1, 24))

        # Sections
        for section in content.sections:
            story.extend(self._add_section(section))

        # Conclusion
        if content.conclusion:
            story.append(Spacer(1, 12))
            story.append(Paragraph(content.conclusion, self.styles['LegalBody']))

        return story

    def _add_section(self, section: DocumentSection, level: int = 1) -> List:
        """Add a document section."""
        story = []

        # Heading
        style = self.styles['LegalHeading'] if level == 1 else self.styles['LegalSubheading']
        story.append(Paragraph(section.title.upper(), style))

        # Content
        if section.content:
            story.append(Paragraph(section.content, self.styles['LegalBody']))

        # Subsections
        for subsection in section.subsections:
            story.extend(self._add_section(subsection, level + 1))

        return story

    def _add_numbered_section(self, section: DocumentSection, number: int) -> List:
        """Add a numbered section (for briefs)."""
        story = []

        # Heading with Roman numeral
        roman = self._roman_numeral(number)
        story.append(Paragraph(
            f"{roman}. {section.title.upper()}",
            self.styles['LegalHeading']
        ))

        # Content
        if section.content:
            story.append(Paragraph(section.content, self.styles['LegalBody']))

        story.append(Spacer(1, 12))

        return story

    def _create_case_caption(
        self,
        plaintiff: str,
        defendant: str,
        case_number: str
    ) -> List:
        """Create a case caption."""
        story = []

        caption_data = [
            [f"{plaintiff.upper()},", ""],
            ["\tPlaintiff,", f"Case No. {case_number}" if case_number else ""],
            ["", ""],
            ["v.", ""],
            ["", ""],
            [f"{defendant.upper()},", ""],
            ["\tDefendant.", ""],
        ]

        table = Table(caption_data, colWidths=[3.5*inch, 2.5*inch])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Times-Roman'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(table)

        return story

    def _create_signature_block(self, author: Optional[str]) -> List:
        """Create a signature block."""
        story = []
        story.append(Spacer(1, 36))
        story.append(Paragraph("Respectfully submitted,", self.styles['Normal']))
        story.append(Spacer(1, 36))
        story.append(Paragraph("_" * 40, self.styles['Normal']))
        if author:
            story.append(Paragraph(author, self.styles['Normal']))
        story.append(Paragraph("Attorney for [Party]", self.styles['Normal']))
        return story

    def _create_contract_article(self, section: DocumentSection, number: int) -> List:
        """Create a contract article."""
        story = []

        story.append(Paragraph(
            f"ARTICLE {number}",
            self.styles['LegalTitle']
        ))
        story.append(Paragraph(
            section.title.upper(),
            self.styles['LegalCaption']
        ))
        story.append(Spacer(1, 12))

        if section.content:
            story.append(Paragraph(section.content, self.styles['LegalBodySingle']))

        story.append(Spacer(1, 24))

        return story

    def _create_contract_signatures(self) -> List:
        """Create contract signature blocks."""
        story = []

        story.append(Paragraph(
            "IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.",
            self.styles['LegalBodySingle']
        ))
        story.append(Spacer(1, 36))

        sig_data = [
            ["[PARTY 1 NAME]", "[PARTY 2 NAME]"],
            ["", ""],
            ["By: _________________________", "By: _________________________"],
            ["Name:", "Name:"],
            ["Title:", "Title:"],
            ["Date:", "Date:"],
        ]

        table = Table(sig_data, colWidths=[3*inch, 3*inch])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Times-Roman'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ]))
        story.append(table)

        return story

    def _roman_numeral(self, num: int) -> str:
        """Convert number to Roman numeral."""
        val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
        syms = ['M', 'CM', 'D', 'CD', 'C', 'XC', 'L', 'XL', 'X', 'IX', 'V', 'IV', 'I']
        roman_num = ''
        i = 0
        while num > 0:
            for _ in range(num // val[i]):
                roman_num += syms[i]
                num -= val[i]
            i += 1
        return roman_num
