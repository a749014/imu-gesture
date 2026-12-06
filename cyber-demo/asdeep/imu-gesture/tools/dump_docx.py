import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    from docx.oxml.ns import qn
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def main(path: str) -> None:
    doc = Document(path)
    for i, block in enumerate(iter_block_items(doc)):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                print(f"[P{i}][{block.style.name}] {text}")
        else:
            print(f"[T{i}] table {len(block.rows)}x{len(block.columns)}")
            for r, row in enumerate(block.rows):
                cells = [c.text.replace("\n", " / ").strip() for c in row.cells]
                print(f"    R{r}: " + " | ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
