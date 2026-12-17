
import re
import pymupdf

from io import BytesIO
from pathlib import Path
from docx import Document


# ==================================================
# 1. TEXT CLEANING
# ==================================================


def clean_extracted_text(text):

    # Remove soft hyphens.
    text = text.replace("\u00ad", "")

    # Repair words split across PDF lines.
    text = re.sub(
        r"(?<=[A-Za-z])-[ \t]*\r?\n[ \t]*(?=[a-z])",
        "",
        text
    )

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ==================================================
# 2. ABSTRACT EXTRACTION
# ==================================================


def extract_abstract(text):

    # Detect common abstract heading formats.
    abstract_pattern = (
        r"(?im)^[ \t]*"
        r"(?:A\s*B\s*S\s*T\s*R\s*A\s*C\s*T)"
        r"\b[ \t]*[:.\-–—]?[ \t]*"
    )

    match = re.search(
        abstract_pattern,
        text
    )

    if not match:
        return ""

    abstract_text = text[match.end():].strip()

    # Detect the next research paper section.
    ending_pattern = (
        r"(?im)^[ \t]*(?:"
        r"key\s*words?\b|"
        r"index\s+terms?\b|"
        r"CCS\s+concepts\b|"
        r"ACM\s+reference\s+format\b|"
        r"arXiv\s*:|"
        r"subject\s+classification\b|"
        r"article\s+info\b|"
        r"article\s+history\b|"
        r"(?:\d+(?:\.\d+)*[.)]?\s+|"
        r"[IVX]+[.)]\s+)?"
        r"introduction\b|"
        r"(?:\d+[.)]?\s+)?"
        r"background\b|"
        r"(?:\d+[.)]?\s+)?"
        r"related\s+work\b"
        r")"
    )

    # Detect publisher and copyright statements.
    # These may appear on the same line as the abstract.
    publisher_pattern = (
        r"(?i)(?:"
        r"©\s*(?:19|20)\d{2}\b|"
        r"\(c\)\s*(?:19|20)\d{2}\b|"
        r"copyright\s*(?:©\s*)?(?:19|20)\d{2}\b|"
        r"published\s+by\s+elsevier\b|"
        r"this\s+is\s+an\s+open[\s-]+access\s+article\b|"
        r"all\s+rights\s+reserved\b|"
        r"peer[\s-]+review\s+under\s+responsibility\b|"
        r"distributed\s+under\s+the\s+terms\s+of\b"
        r")"
    )

    ending_match = re.search(
        ending_pattern,
        abstract_text
    )

    publisher_match = re.search(
        publisher_pattern,
        abstract_text
    )

    # Find the earliest valid abstract ending.
    ending_positions = []

    if ending_match:
        ending_positions.append(
            ending_match.start()
        )

    if publisher_match:
        ending_positions.append(
            publisher_match.start()
        )

    if ending_positions:

        abstract_text = abstract_text[
            :min(ending_positions)
        ]

    else:

        # Fallback when no ending marker is found.
        paragraphs = re.split(
            r"\n\s*\n",
            abstract_text
        )

        abstract_text = paragraphs[0]

    return clean_extracted_text(
        abstract_text
    )



# ==================================================
# 3. TITLE CANDIDATE VALIDATION
# ==================================================

def valid_title_candidate(text):

    text = clean_extracted_text(text)

    if len(text) < 10:
        return False

    if len(text) > 500:
        return False

    if len(text.split()) < 2:
        return False

    if "@" in text:
        return False

    if re.match(
        r"(?i)^(abstract|keywords|"
        r"index terms|introduction|"
        r"arxiv|doi|copyright|"
        r"proceedings|university|"
        r"department|conference|"
        r"journal)\b",
        text
    ):
        return False

    return True


# ==================================================
# 4. PDF TITLE EXTRACTION
# ==================================================

def extract_pdf_title(page):

    page_data = page.get_text("dict")

    candidates = []

    for block in page_data["blocks"]:

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            if not spans:
                continue

            line_text = " ".join(
                span["text"].strip()
                for span in spans
                if span["text"].strip()
            )

            line_text = clean_extracted_text(
                line_text
            )

            font_size = max(
                span["size"]
                for span in spans
            )

            y_position = line["bbox"][1]

            # Titles are normally located
            # in the upper part of page one.

            if y_position > page.rect.height * 0.5:
                continue

            candidates.append({
                "text": line_text,
                "font_size": font_size,
                "y_position": y_position,
                "bottom": line["bbox"][3]
            })

    if not candidates:
        return ""

    candidates.sort(
        key=lambda item: item["y_position"]
    )

    # Select the largest plausible title line.

    valid_candidates = [
        item for item in candidates
        if valid_title_candidate(item["text"])
    ]

    if not valid_candidates:
        return ""

    main_title = max(
        valid_candidates,
        key=lambda item: (
            item["font_size"],
            -item["y_position"]
        )
    )

    title_index = candidates.index(
        main_title
    )

    selected_lines = [main_title]

    # Include adjacent lines with similar
    # font sizes for multi-line titles.

    for index in range(
        title_index - 1,
        -1,
        -1
    ):

        current = candidates[index]

        next_line = selected_lines[0]

        same_size = abs(
            current["font_size"]
            - main_title["font_size"]
        ) <= 1.0

        close_position = (
            next_line["y_position"]
            - current["bottom"]
        ) <= main_title["font_size"]

        if (
            same_size
            and close_position
            and current["text"]
            and "@" not in current["text"]
        ):

            selected_lines.insert(
                0,
                current
            )

        else:
            break

    for index in range(
        title_index + 1,
        len(candidates)
    ):

        current = candidates[index]

        previous_line = selected_lines[-1]

        same_size = abs(
            current["font_size"]
            - main_title["font_size"]
        ) <= 1.0

        close_position = (
            current["y_position"]
            - previous_line["bottom"]
        ) <= main_title["font_size"]

        if (
            same_size
            and close_position
            and current["text"]
            and "@" not in current["text"]
            and not re.match(
                r"(?i)^abstract\b",
                current["text"]
            )
        ):

            selected_lines.append(current)

        else:
            break

    title = " ".join(
        item["text"]
        for item in selected_lines
    )

    return clean_extracted_text(title)


# ==================================================
# 5. PDF DOCUMENT EXTRACTION
# ==================================================

def extract_pdf(file_bytes):

    warnings = []

    with pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    ) as document:

        if document.needs_pass:

            raise ValueError(
                "Password-protected PDFs "
                "are not supported."
            )

        if len(document) == 0:

            raise ValueError(
                "The PDF document is empty."
            )

        title = extract_pdf_title(
            document[0]
        )

        # Research paper abstracts normally
        # appear within the first three pages.

        pages_to_read = min(
            3,
            len(document)
        )

        text_parts = []

        for index in range(pages_to_read):

            page = document[index]

            text_parts.append(
                page.get_text(
                    "text",
                    sort=False
                )
            )

        extracted_text = "\n".join(
            text_parts
        )

        if not extracted_text.strip():

            raise ValueError(
                "No selectable text was found. "
                "Scanned PDFs are not supported."
            )

        # Use PDF metadata as a fallback.

        if not title:

            metadata_title = (
                document.metadata or {}
            ).get("title", "")

            if valid_title_candidate(
                metadata_title or ""
            ):

                title = clean_extracted_text(
                    metadata_title
                )

        abstract = extract_abstract(
            extracted_text
        )

        if not title:

            warnings.append(
                "Title could not be detected."
            )

        if not abstract:

            warnings.append(
                "Abstract could not be detected."
            )

        return {
            "title": title,
            "abstract": abstract,
            "file_type": "PDF",
            "total_pages": len(document),
            "warnings": warnings
        }


# ==================================================
# 6. WORD TITLE EXTRACTION
# ==================================================

def extract_word_title(document):

    candidates = []

    # Inspect early paragraphs before abstract.

    for paragraph in document.paragraphs[:30]:

        text = clean_extracted_text(
            paragraph.text
        )

        if re.match(
            r"(?i)^abstract\b",
            text
        ):

            break

        if not valid_title_candidate(text):
            continue

        style_name = (
            paragraph.style.name
            if paragraph.style
            else ""
        )

        # Prefer the Word Title style.

        if style_name.lower() == "title":

            return text

        font_sizes = [
            run.font.size.pt
            for run in paragraph.runs
            if run.font.size is not None
        ]

        if (
            paragraph.style
            and paragraph.style.font.size
            is not None
        ):

            font_sizes.append(
                paragraph.style.font.size.pt
            )

        font_size = (
            max(font_sizes)
            if font_sizes
            else 0
        )

        candidates.append({
            "text": text,
            "font_size": font_size
        })

    if candidates:

        best = max(
            candidates,
            key=lambda item: item["font_size"]
        )

        return best["text"]

    return ""


# ==================================================
# 7. WORD DOCUMENT EXTRACTION
# ==================================================

def extract_docx(file_bytes):

    warnings = []

    document = Document(
        BytesIO(file_bytes)
    )

    title = extract_word_title(
        document
    )

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    if not paragraphs:

        raise ValueError(
            "No readable paragraphs were "
            "found in the Word document."
        )

    extracted_text = "\n\n".join(
        paragraphs
    )

    abstract = extract_abstract(
        extracted_text
    )

    if not title:

        metadata_title = (
            document.core_properties.title
        )

        if valid_title_candidate(
            metadata_title or ""
        ):

            title = clean_extracted_text(
                metadata_title
            )

    if not title:

        warnings.append(
            "Title could not be detected."
        )

    if not abstract:

        warnings.append(
            "Abstract could not be detected."
        )

    return {
        "title": title,
        "abstract": abstract,
        "file_type": "DOCX",
        "total_paragraphs": len(paragraphs),
        "warnings": warnings
    }


# ==================================================
# 8. MAIN DOCUMENT EXTRACTION FUNCTION
# ==================================================

def extract_document(file_bytes, filename):

    if not file_bytes:

        raise ValueError(
            "The uploaded document is empty."
        )

    extension = Path(
        filename
    ).suffix.lower()

    if extension == ".pdf":

        result = extract_pdf(
            file_bytes
        )

    elif extension == ".docx":

        result = extract_docx(
            file_bytes
        )

    else:

        raise ValueError(
            "Unsupported file format. "
            "Please upload PDF or DOCX."
        )

    result["filename"] = filename

    result["title_detected"] = bool(
        result["title"]
    )

    result["abstract_detected"] = bool(
        result["abstract"]
    )

    result["extraction_success"] = (
        result["title_detected"]
        and result["abstract_detected"]
    )

    if (
        result["abstract"]
        and len(result["abstract"].split()) < 20
    ):

        result["warnings"].append(
            "The extracted abstract is unusually "
            "short. Please verify its completeness."
        )

    return result


# ==================================================
# 9. MODULE VERIFICATION
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("DOCUMENT EXTRACTION MODULE")
    print("STEP 14.9.2")
    print("=" * 60)

    sample_text = """
    Abstract
    This study proposes a machine learning
    approach for automated research paper
    classification using lexical and semantic
    feature representations.

    Keywords: Machine Learning, Classification

    1. Introduction
    Research paper classification is important
    for conference management.
    """

    extracted = extract_abstract(
        sample_text
    )

    expected = (
        "This study proposes a machine learning "
        "approach for automated research paper "
        "classification using lexical and semantic "
        "feature representations."
    )

    assert extracted == expected

    print("\nABSTRACT EXTRACTION TEST")

    print("Extracted Abstract:")

    print(extracted)

    print("\nAbstract Detection: PASS")

    print("Abstract Ending Detection: PASS")

    print("Text Cleaning: PASS")

    print("Supported Formats: PDF, DOCX")

    print("Module Verification: PASS")

    print("\nDOCUMENT EXTRACTION MODULE READY.")
