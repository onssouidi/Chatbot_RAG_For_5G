"""Extract one section from each of the two required 5G specifications."""
import json
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader


WORKSPACE = Path(__file__).resolve().parent.parent
CORPUS = WORKSPACE / "data" / "corpus"
ARTIFACTS = WORKSPACE / "artifacts"


def scope_text(lines):
    """Collect the content between the Scope and References headings."""
    start = next(
        i for i, line in enumerate(lines) if re.fullmatch(r"1\s+Scope", line)
    )
    end = next(
        i for i in range(start + 1, len(lines))
        if re.fullmatch(r"2\s+References", lines[i])
    )
    body = "\n".join(line for line in lines[start + 1:end] if line)
    if not body:
        raise ValueError("The Scope section has no body text.")
    return body


def make_record(specification, version, source, body):
    return {
        "specification": specification,
        "release": 18,
        "version": version,
        "section": "1",
        "title": "Scope",
        "source": source,
        "text": body,
    }


def main():
    pdf_path = CORPUS / "ts_123501v181200p.pdf"
    docx_path = CORPUS / "24501-ie0.docx"

    # PDF page 24 contains both headings. Python page indices start at 0.
    pdf = PdfReader(pdf_path)
    pdf_lines = [line.strip() for line in pdf.pages[23].extract_text().splitlines()]
    docx_lines = [paragraph.text.strip() for paragraph in Document(docx_path).paragraphs]

    records = [
        make_record("TS 23.501", "18.12.0", pdf_path.name, scope_text(pdf_lines)),
        make_record("TS 24.501", "18.14.0", docx_path.name, scope_text(docx_lines)),
    ]
    output = ARTIFACTS / "scope_samples.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['specification']} section {record['section']}: "
              f"{len(record['text'])} characters")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

