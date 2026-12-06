"""Build searchable JSONL chunks from the two required Release 18 specifications."""

import argparse
import json
import re
import textwrap
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path

import pypdfium2
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


WORKSPACE = Path(__file__).resolve().parent.parent
CORPUS = WORKSPACE / "data" / "corpus"
ARTIFACTS = WORKSPACE / "artifacts"
HEADING = re.compile(
    r"(?P<section>Annex\s+[A-Z]+|[A-Z](?:\.\d+[A-Za-z]*)+|\d+[A-Za-z]*(?:\.\d+[A-Za-z]*)*)"
    r"(?:\s*:\s*|\s+)(?P<title>\S.*)"
)
CHUNK_SIZE = 1800


def walk_bookmarks(items):
    for item in items:
        if isinstance(item, list):
            yield from walk_bookmarks(item)
        else:
            yield item


def pdf_sections(path):
    reader = PdfReader(path)
    bookmarks = []
    for item in walk_bookmarks(reader.outline):
        heading = HEADING.fullmatch(" ".join(item.title.split()))
        if heading:
            page_index = reader.get_destination_page_number(item)
            if page_index is None or page_index < 0 or item.top is None:
                raise ValueError(f"Missing bookmark coordinates: {item.title}")
            bookmarks.append((heading, page_index, float(item.top)))

    if not bookmarks or bookmarks[0][0]["section"] != "1":
        raise ValueError("Expected the PDF outline to start at numbered section 1.")
    positions = [(page, -top) for _, page, top in bookmarks]
    if positions != sorted(positions):
        raise ValueError("PDF section bookmarks are out of reading order.")

    with pypdfium2.PdfDocument(path) as pdf:
        end_of_pdf = (None, len(pdf), 0)
        for (heading, first_page, start_top), (_, end_page, end_top) in zip(
            bookmarks, bookmarks[1:] + [end_of_pdf]
        ):
            lines = []
            for index in range(first_page, min(end_page + 1, len(pdf))):
                bottom = max(50, end_top) if index == end_page else 50
                with closing(pdf[index]) as page:
                    top = start_top if index == first_page else page.get_height() - 55
                    if top <= bottom:
                        continue
                    with closing(page.get_textpage()) as textpage:
                        text = textpage.get_text_bounded(
                            left=0, bottom=bottom, right=page.get_width(), top=top
                        )
                lines.extend(line.strip() for line in text.splitlines() if line.strip())

            expected = heading["section"] + " " + heading["title"]
            actual = " ".join(lines[0].split()) if lines else ""
            if actual == expected:
                lines.pop(0)
            last_page = min(end_page + 1, len(pdf))
            yield heading, lines, {"pdf_page_start": first_page + 1, "pdf_page_end": last_page}


def docx_sections(path):
    document = Document(path)
    current = None
    lines = []
    for block in document.element.body:
        if block.tag == qn("w:p"):
            paragraph = Paragraph(block, document)
            text = paragraph.text.strip()
            styles = block.xpath("./w:pPr/w:pStyle/@w:val")
            heading = HEADING.fullmatch(" ".join(text.split()))
            if heading and any(style.startswith(("Heading", "Annex")) for style in styles):
                if current:
                    yield current, lines, {}
                current, lines = heading, []
            elif current and text:
                lines.append(text)
        elif current and block.tag == qn("w:tbl"):
            for row in block.xpath("./w:tr"):
                cells = [
                    " ".join("".join(cell.xpath(".//w:t/text()")).split())
                    for cell in row.xpath("./w:tc")
                ]
                if any(cells):
                    lines.append(" | ".join(cells))
    if not current:
        raise ValueError("No numbered Word headings found.")
    yield current, lines, {}


def chunk_lines(lines):
    chunk = []
    length = 0
    for line in lines:
        parts = [line] if len(line) <= CHUNK_SIZE else textwrap.wrap(line, CHUNK_SIZE)
        for part in parts:
            if chunk and length + 1 + len(part) > CHUNK_SIZE:
                yield "\n".join(chunk)
                chunk, length = [], 0
            if chunk:
                length += 1
            chunk.append(part)
            length += len(part)
    if chunk:
        yield "\n".join(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sections-per-spec", type=int, help="Only parse the first N sections")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "chunks.jsonl")
    args = parser.parse_args()
    if args.sections_per_spec is not None and args.sections_per_spec < 1:
        parser.error("--sections-per-spec must be positive")

    sources = [
        ("TS 23.501", "18.12.0", "ts_123501v181200p.pdf", pdf_sections),
        ("TS 24.501", "18.14.0", "24501-ie0.docx", docx_sections),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for spec, version, filename, parse in sources:
            sections = parse(CORPUS / filename)
            section_count = chunk_count = 0
            chunks_by_section = Counter()
            try:
                for heading, lines, location in islice(sections, args.sections_per_spec):
                    section_count += 1
                    for body in chunk_lines(lines):
                        section = heading["section"]
                        chunks_by_section[section] += 1
                        record = {
                            "specification": spec,
                            "release": 18,
                            "version": version,
                            "section": section,
                            "title": heading["title"],
                            "source": filename,
                            **location,
                            "section_chunk": chunks_by_section[section],
                            "text": body,
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        chunk_count += 1
            finally:
                sections.close()
            print(f"{spec}: {section_count} headings, {chunk_count} chunks")
    temporary.replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

