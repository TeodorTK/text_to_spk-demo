"""
PDF text extraction.

Strategy
--------
1. `pdfplumber` is used first: it keeps reading order and punctuation better than
   most extractors and returns the embedded Unicode as-is, which matters for
   Romanian diacritics (ă â î ș ț).
2. If pdfplumber yields suspiciously little text on a page, `pypdf` is tried as a
   fallback for that page.
3. Pages are kept separate on purpose - the cleaner needs page boundaries in
   order to detect repeating headers/footers and page numbers.

There is no OCR here: a scanned PDF (images only) will produce (almost) no text
and `ExtractionResult.looks_scanned` will be True so the UI can warn the user.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    pages: list[str]
    n_pages: int
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def raw_text(self) -> str:
        return "\n\n".join(self.pages)

    @property
    def n_chars(self) -> int:
        return sum(len(p) for p in self.pages)

    @property
    def looks_scanned(self) -> bool:
        """Heuristic: a text PDF holds far more than 100 characters per page."""
        if self.n_pages == 0:
            return False
        return (self.n_chars / self.n_pages) < 100


def _extract_with_pdfplumber(data: bytes) -> tuple[list[str], dict]:
    import pdfplumber

    pages: list[str] = []
    meta: dict = {}
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        meta = {k: str(v) for k, v in (pdf.metadata or {}).items()}
        for page in pdf.pages:
            # x_tolerance/y_tolerance tuned so that accented glyphs and
            # narrow characters are not glued to their neighbours.
            text = page.extract_text(x_tolerance=1.5, y_tolerance=3, layout=False) or ""
            pages.append(text)
    return pages, meta


def _extract_with_pypdf(data: bytes) -> tuple[list[str], dict]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")  # many "protected" academic PDFs use an empty password
        except Exception:  # pragma: no cover - depends on the file
            raise ValueError("The PDF is password protected and cannot be read.")
    meta = {k.lstrip("/"): str(v) for k, v in (reader.metadata or {}).items()}
    pages = [(page.extract_text() or "") for page in reader.pages]
    return pages, meta


def extract_pdf(data: bytes, filename: str = "document.pdf") -> ExtractionResult:
    """Extract text from PDF bytes, page by page."""
    warnings: list[str] = []
    pages: list[str] = []
    metadata: dict = {}

    try:
        pages, metadata = _extract_with_pdfplumber(data)
    except Exception as exc:  # noqa: BLE001 - we deliberately fall back
        logger.warning("pdfplumber failed on %s: %s", filename, exc)
        warnings.append(f"pdfplumber could not open the file ({exc}); using pypdf instead.")

    if not pages:
        pages, metadata = _extract_with_pypdf(data)
    else:
        # Per-page rescue: pdfplumber occasionally returns an empty page where
        # pypdf succeeds (unusual font encodings).
        empty_idx = [i for i, p in enumerate(pages) if len(p.strip()) < 20]
        if empty_idx:
            try:
                alt_pages, _ = _extract_with_pypdf(data)
                rescued = 0
                for i in empty_idx:
                    if i < len(alt_pages) and len(alt_pages[i].strip()) > len(pages[i].strip()):
                        pages[i] = alt_pages[i]
                        rescued += 1
                if rescued:
                    warnings.append(f"{rescued} page(s) re-extracted with pypdf.")
            except Exception as exc:  # noqa: BLE001
                logger.debug("pypdf rescue failed: %s", exc)

    metadata.setdefault("Title", filename)
    result = ExtractionResult(
        pages=pages, n_pages=len(pages), metadata=metadata, warnings=warnings
    )
    if result.looks_scanned:
        result.warnings.append(
            "Very little selectable text was found. This PDF is probably a scan; "
            "run it through OCR (e.g. `ocrmypdf in.pdf out.pdf -l ron`) first."
        )
    return result
