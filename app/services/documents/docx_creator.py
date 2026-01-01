"""
DOCX Creator - Creates legal documents in Word format.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
from io import BytesIO

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE

logger = logging.getLogger(__name__)


@dataclass
class DocumentSection:
    """A section in a legal document."""
    title: str
    content: str
    subsections: List["DocumentSection"] = field(default_factory=list)


@dataclass
class LegalDocumentContent:
    """Content for a legal document."""
    title: str
    document_type: str  # memo, brief, motion, contract, letter
    date: datetime = field(default_factory=datetime.now)
    matter: Optional[str] = None
    client: Optional[str] = None
    author: Optional[str] = None
    recipient: Optional[str] = None
    subject: Optional[str] = None
    sections: List[DocumentSection] = field(default_factory=list)
    conclusion: Optional[str] = None
    attachments: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocxCreator:
    """Creates legal documents in DOCX format."""

    def __init__(self):
        """Initialize the DOCX creator."""
        self._setup_styles_map()

    def _setup_styles_map(self):
        """Setup style mappings for different document types."""
        self.doc_templates = {
            "memo": self._create_memo_template,
            "brief": self._create_brief_template,
            "motion": self._create_motion_template,
            "letter": self._create_letter_template,
            "contract": self._create_contract_template,
        }

    def create_document(
        self,
        content: LegalDocumentContent,
        output_path: Optional[Path] = None,
    ) -> BytesIO:
        """Create a legal document.

        Args:
            content: Document content
            output_path: Optional path to save file

        Returns:
            BytesIO buffer with document
        """
        doc = Document()

        # Setup styles
        self._setup_document_styles(doc)

        # Get template function
        template_func = self.doc_templates.get(
            content.document_type,
            self._create_generic_template
        )

        # Apply template
        template_func(doc, content)

        # Save to buffer
        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)

        # Optionally save to file
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            doc.save(output_path)

        return buffer

    def _setup_document_styles(self, doc: Document):
        """Setup document styles for legal formatting."""
        styles = doc.styles

        # Title style
        try:
            title_style = styles.add_style('LegalTitle', WD_STYLE_TYPE.PARAGRAPH)
        except ValueError:
            title_style = styles['LegalTitle']

        title_style.font.name = 'Times New Roman'
        title_style.font.size = Pt(14)
        title_style.font.bold = True
        title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_style.paragraph_format.space_after = Pt(12)

        # Heading style
        try:
            heading_style = styles.add_style('LegalHeading', WD_STYLE_TYPE.PARAGRAPH)
        except ValueError:
            heading_style = styles['LegalHeading']

        heading_style.font.name = 'Times New Roman'
        heading_style.font.size = Pt(12)
        heading_style.font.bold = True
        heading_style.paragraph_format.space_before = Pt(12)
        heading_style.paragraph_format.space_after = Pt(6)

        # Body style
        try:
            body_style = styles.add_style('LegalBody', WD_STYLE_TYPE.PARAGRAPH)
        except ValueError:
            body_style = styles['LegalBody']

        body_style.font.name = 'Times New Roman'
        body_style.font.size = Pt(12)
        body_style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        body_style.paragraph_format.first_line_indent = Inches(0.5)
        body_style.paragraph_format.space_after = Pt(0)

    def _create_memo_template(self, doc: Document, content: LegalDocumentContent):
        """Create a legal memorandum."""
        # Header
        header = doc.add_paragraph()
        header.alignment = WD_ALIGN_PARAGRAPH.CENTER
        header_run = header.add_run("LEGAL MEMORANDUM")
        header_run.bold = True
        header_run.font.size = Pt(14)

        doc.add_paragraph()

        # Memo header fields
        if content.recipient:
            self._add_memo_field(doc, "TO:", content.recipient)
        if content.author:
            self._add_memo_field(doc, "FROM:", content.author)
        self._add_memo_field(doc, "DATE:", content.date.strftime("%B %d, %Y"))
        if content.subject:
            self._add_memo_field(doc, "RE:", content.subject)
        if content.matter:
            self._add_memo_field(doc, "MATTER:", content.matter)

        # Divider
        doc.add_paragraph("_" * 60)
        doc.add_paragraph()

        # Sections
        for section in content.sections:
            self._add_section(doc, section)

        # Conclusion
        if content.conclusion:
            conclusion_heading = doc.add_paragraph()
            run = conclusion_heading.add_run("CONCLUSION")
            run.bold = True
            conclusion_para = doc.add_paragraph(content.conclusion)
            conclusion_para.paragraph_format.first_line_indent = Inches(0.5)

    def _create_brief_template(self, doc: Document, content: LegalDocumentContent):
        """Create a legal brief."""
        # Caption
        caption = doc.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_run = caption.add_run("IN THE UNITED STATES DISTRICT COURT")
        caption_run.font.size = Pt(12)
        caption_run.bold = True

        if content.metadata.get("court"):
            court = doc.add_paragraph()
            court.alignment = WD_ALIGN_PARAGRAPH.CENTER
            court.add_run(content.metadata["court"])

        doc.add_paragraph()

        # Case caption
        if content.metadata.get("plaintiff") and content.metadata.get("defendant"):
            self._add_case_caption(
                doc,
                content.metadata["plaintiff"],
                content.metadata["defendant"],
                content.metadata.get("case_number", "")
            )

        doc.add_paragraph()

        # Title
        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title.add_run(content.title.upper())
        title_run.bold = True

        doc.add_paragraph()

        # Sections
        for i, section in enumerate(content.sections):
            self._add_numbered_section(doc, section, i + 1)

        # Conclusion
        if content.conclusion:
            doc.add_paragraph()
            conclusion_heading = doc.add_paragraph()
            run = conclusion_heading.add_run("CONCLUSION")
            run.bold = True
            conclusion_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

            conclusion_para = doc.add_paragraph(content.conclusion)
            conclusion_para.paragraph_format.first_line_indent = Inches(0.5)

        # Signature block
        self._add_signature_block(doc, content.author)

    def _create_motion_template(self, doc: Document, content: LegalDocumentContent):
        """Create a motion document."""
        # Similar to brief but with motion-specific formatting
        self._create_brief_template(doc, content)

    def _create_letter_template(self, doc: Document, content: LegalDocumentContent):
        """Create a legal letter."""
        # Letterhead placeholder
        letterhead = doc.add_paragraph()
        letterhead.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = letterhead.add_run("[LAW FIRM NAME]")
        run.bold = True
        run.font.size = Pt(14)

        doc.add_paragraph()
        doc.add_paragraph(content.date.strftime("%B %d, %Y"))
        doc.add_paragraph()

        # Recipient
        if content.recipient:
            doc.add_paragraph(content.recipient)
            doc.add_paragraph()

        # Subject
        if content.subject:
            re_para = doc.add_paragraph()
            re_para.add_run("Re: ").bold = True
            re_para.add_run(content.subject)
            doc.add_paragraph()

        # Salutation
        doc.add_paragraph("Dear Sir or Madam:")
        doc.add_paragraph()

        # Body
        for section in content.sections:
            para = doc.add_paragraph(section.content)
            para.paragraph_format.first_line_indent = Inches(0.5)
            para.paragraph_format.space_after = Pt(12)

        # Closing
        doc.add_paragraph()
        doc.add_paragraph("Sincerely,")
        doc.add_paragraph()
        doc.add_paragraph()
        if content.author:
            doc.add_paragraph(content.author)

    def _create_contract_template(self, doc: Document, content: LegalDocumentContent):
        """Create a contract document."""
        # Title
        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title.add_run(content.title.upper())
        title_run.bold = True
        title_run.font.size = Pt(14)

        doc.add_paragraph()

        # Parties
        parties = doc.add_paragraph()
        parties.add_run("This Agreement is entered into as of ")
        parties.add_run(content.date.strftime("%B %d, %Y")).bold = True
        parties.add_run(" by and between the parties identified herein.")

        doc.add_paragraph()

        # Recitals
        if content.metadata.get("recitals"):
            recitals_heading = doc.add_paragraph()
            recitals_heading.add_run("RECITALS").bold = True

            for recital in content.metadata["recitals"]:
                para = doc.add_paragraph()
                para.add_run("WHEREAS, ").bold = True
                para.add_run(recital)

        doc.add_paragraph()

        # Agreement
        agreement = doc.add_paragraph()
        agreement.add_run("NOW, THEREFORE, ").bold = True
        agreement.add_run("in consideration of the mutual covenants and agreements set forth herein, the parties agree as follows:")

        doc.add_paragraph()

        # Articles/Sections
        for i, section in enumerate(content.sections):
            self._add_contract_article(doc, section, i + 1)

        # Signature blocks
        doc.add_paragraph()
        self._add_contract_signatures(doc)

    def _create_generic_template(self, doc: Document, content: LegalDocumentContent):
        """Create a generic legal document."""
        # Title
        title = doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title.add_run(content.title.upper())
        title_run.bold = True

        doc.add_paragraph()
        doc.add_paragraph(f"Date: {content.date.strftime('%B %d, %Y')}")
        doc.add_paragraph()

        # Sections
        for section in content.sections:
            self._add_section(doc, section)

        # Conclusion
        if content.conclusion:
            doc.add_paragraph()
            conclusion_para = doc.add_paragraph(content.conclusion)

    def _add_memo_field(self, doc: Document, label: str, value: str):
        """Add a memo header field."""
        para = doc.add_paragraph()
        para.add_run(f"{label}\t").bold = True
        para.add_run(value)

    def _add_section(self, doc: Document, section: DocumentSection, level: int = 1):
        """Add a document section."""
        # Heading
        heading = doc.add_paragraph()
        heading_run = heading.add_run(section.title.upper())
        heading_run.bold = True
        heading.paragraph_format.space_before = Pt(12)

        # Content
        if section.content:
            content_para = doc.add_paragraph(section.content)
            content_para.paragraph_format.first_line_indent = Inches(0.5)

        # Subsections
        for subsection in section.subsections:
            self._add_section(doc, subsection, level + 1)

    def _add_numbered_section(self, doc: Document, section: DocumentSection, number: int):
        """Add a numbered section (for briefs)."""
        heading = doc.add_paragraph()
        heading_run = heading.add_run(f"{self._roman_numeral(number)}. {section.title.upper()}")
        heading_run.bold = True

        if section.content:
            content_para = doc.add_paragraph(section.content)
            content_para.paragraph_format.first_line_indent = Inches(0.5)
            content_para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE

    def _add_case_caption(
        self,
        doc: Document,
        plaintiff: str,
        defendant: str,
        case_number: str
    ):
        """Add a case caption."""
        table = doc.add_table(rows=3, cols=2)

        # Plaintiff
        table.cell(0, 0).text = plaintiff.upper() + ","
        table.cell(0, 1).text = ""

        # v.
        table.cell(1, 0).text = "\tPlaintiff,"
        v_cell = table.cell(1, 1)
        v_cell.text = f"Case No. {case_number}" if case_number else ""

        # Defendant
        table.cell(2, 0).text = f"v.\n\n{defendant.upper()},\n\tDefendant."

    def _add_signature_block(self, doc: Document, author: Optional[str]):
        """Add a signature block."""
        doc.add_paragraph()
        doc.add_paragraph()
        doc.add_paragraph("Respectfully submitted,")
        doc.add_paragraph()
        doc.add_paragraph()
        doc.add_paragraph("_" * 40)
        if author:
            doc.add_paragraph(author)
        doc.add_paragraph("Attorney for [Party]")

    def _add_contract_article(self, doc: Document, section: DocumentSection, number: int):
        """Add a contract article."""
        heading = doc.add_paragraph()
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        heading_run = heading.add_run(f"ARTICLE {number}")
        heading_run.bold = True

        subheading = doc.add_paragraph()
        subheading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        subheading.add_run(section.title.upper())

        if section.content:
            content_para = doc.add_paragraph(section.content)
            content_para.paragraph_format.first_line_indent = Inches(0.5)

        doc.add_paragraph()

    def _add_contract_signatures(self, doc: Document):
        """Add contract signature blocks."""
        table = doc.add_table(rows=4, cols=2)

        table.cell(0, 0).text = "[PARTY 1 NAME]"
        table.cell(0, 1).text = "[PARTY 2 NAME]"

        table.cell(1, 0).text = ""
        table.cell(1, 1).text = ""

        table.cell(2, 0).text = "By: _________________________"
        table.cell(2, 1).text = "By: _________________________"

        table.cell(3, 0).text = "Name:\nTitle:\nDate:"
        table.cell(3, 1).text = "Name:\nTitle:\nDate:"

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
