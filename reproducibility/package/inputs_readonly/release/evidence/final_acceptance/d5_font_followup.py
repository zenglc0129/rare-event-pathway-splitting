"""Check embedded font resources, including PDF Type 3 CharProcs, against both copies."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import pymupdf


def font_resources(path):
    resources = []
    with pymupdf.open(path) as document:
        fonts = {entry[:4] for page in document for entry in page.get_fonts()}
        for number, suffix, font_type, name in sorted(fonts):
            if font_type == "Type3":
                kind, value = document.xref_get_key(number, "CharProcs")
                if kind == "xref":
                    value = document.xref_object(int(value.split()[0]))
                else:
                    assert kind == "dict", (number, kind)
                glyphs = re.findall(r"/([^\s/<>()\[\]]+)\s+(\d+)\s+\d+\s+R", value)
                assert glyphs and len(glyphs) == len(set(g for g, _ in glyphs))
                for glyph, ref in glyphs:
                    assert document.xref_is_stream(int(ref)) and document.xref_stream(int(ref)), glyph
                resources.append(dict(name=name, type=font_type, glyph_streams=len(glyphs)))
            else:
                data = document.extract_font(number)[-1]
                assert data, (path, number, name, suffix)
                resources.append(dict(name=name, type=font_type, embedded_bytes=len(data)))
    return resources


if __name__ == "__main__":
    root = Path(sys.argv[1])
    comparisons = json.loads((root / "visual_compare/pdf_comparison.json").read_text())
    results = {"time_utc": datetime.now(timezone.utc).isoformat(), "documents": {}}
    for name, comparison in comparisons.items():
        is_paper = "jcp_revised" in name
        old_dir = root / "candidate" if is_paper else root / "candidate/figures"
        new_dir = root / "build" if is_paper else root
        pages = comparison["pages"]
        assert len(pages) == comparison["page_count"] and all(
            page["text_equal"] and page["different_pixels"] == 0
            and page["old_render_sha256"] == page["new_render_sha256"] for page in pages)
        original, rebuilt = (font_resources(p / (name + ".pdf")) for p in (old_dir, new_dir))
        assert original == rebuilt, name
        print(name, "pages", len(pages), "embedded fonts", len(original), "Type3 glyph counts",
              [item["glyph_streams"] for item in original if item["type"] == "Type3"])
        results["documents"][name] = {"original": original, "rebuilt": rebuilt}
    (root / "font_followup.json").write_text(json.dumps(results, indent=2), encoding="utf8")
