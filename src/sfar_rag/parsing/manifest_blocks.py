"""Assemble the per-page Markdown of the ABP V3.1 guide into one LoadedDocument per manifest block.

Input
-----
- `manifest.json` (the documentary split of the guide: 50 blocks with page ranges, scope,
  shared pages, recommendation ids and common context boxes),
- `pages_md/page_XXX.md` produced by `pdf_text.document_to_markdown` (step 2).

Rules
-----
- Champ 1 (general rules, blocks `01.*`): pages 15-36 are cut at each `### Question :` and
  each question (recommendation box + argumentaire + references) goes to the block whose
  `recommendation_ids` it contains. This recovers the argumentaire pages that are in no
  split PDF.
- Shared pages (`manifest.shared_pages`, e.g. page 48 = end of structural cardiology + start
  of rhythmology): cut at the last `##` heading of the page; the first block listed keeps the
  part before it, the second block the part from it.
- Heading context: each block is prefixed with the CHAMP / PARTIE headings in force at its
  first page, so the chunker builds full section paths ("CHAMP 2 > PARTIE 7 > ...").
- Common context boxes (`context_ids`, e.g. the gynaecology allergy box printed once before
  three blocks): inserted verbatim before the block's first table when the block does not
  already contain them, so the chunker links them to every table row of the block.
- `<!-- page N -->` markers are removed; the page range goes to the metadata.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rag_sfar.ingestion.loader import LoadedDocument
from rag_sfar.schemas import DocumentMetadata

GUIDE_ID = "abp_v31"
GUIDE_TITLE = "RFE Antibioprophylaxie en chirurgie et médecine interventionnelle V3.1"
VERSION_LABEL = "V3.1 (10/07/2026)"
EFFECTIVE_YEAR = 2026
LANDING_URL = "https://sfar.org/antibioprophylaxie-en-chirurgie-et-medecine-interventionnelle/"

CHAMP1_PAGES = range(15, 37)
POPULATION = {"00": "non_specifie", "01": "mixte", "02": "adulte", "03": "pediatrie"}
POP_LABEL = {"00": "Contexte", "01": "Règles générales", "02": "Adulte", "03": "Pédiatrie"}
ROLE_TO_DOC_ROLE = {"work": "recommandation", "reference_context": "annexe", "archive_context": "annexe"}
# Population contexts are the CHAMP titles themselves: already carried by the heading prefix.
HEADING_CONTEXTS = {"C_ADULTE", "C_PED"}

PAGE_MARK_RE = re.compile(r"^<!-- page (\d+) -->\s*$", re.M)
QUESTION_RE = re.compile(r"^### Question\b", re.M)
H2_RE = re.compile(r"^## .*$", re.M)


def _norm(s: str) -> str:
    return re.sub(r"\W+", "", s).lower()


def _read_pages(pages_dir: Path) -> dict[int, str]:
    pages = {}
    for f in sorted(pages_dir.glob("page_*.md")):
        n = int(f.stem.split("_")[1])
        pages[n] = PAGE_MARK_RE.sub("", f.read_text(encoding="utf-8")).strip()
    return pages


def _heading_context(pages: dict[int, str]) -> dict[int, tuple[str | None, str | None]]:
    """(CHAMP heading, PARTIE heading) in force at the START of each page."""
    ctx, champ, partie = {}, None, None
    for n in sorted(pages):
        ctx[n] = (champ, partie)
        for h in H2_RE.findall(pages[n]):
            if re.match(r"^## CHAMP\s+\d", h):
                champ, partie = h, None
            elif re.match(r"^## PARTIE\s+\d", h):
                partie = h
    return ctx


def _split_shared(text: str) -> tuple[str, str]:
    """Cut a shared page at its last `##` heading: (part of 1st block, part of 2nd block)."""
    heads = list(H2_RE.finditer(text))
    if not heads:
        return text, ""
    cut = heads[-1].start()
    return text[:cut].strip(), text[cut:].strip()


def _rec_pattern(rec_id: str) -> re.Pattern:
    # "R1.3.2" is printed "R.1.3.2" once in the guide.
    num = rec_id[1:].lstrip(".")
    return re.compile(rf"^R\.?{re.escape(num)}\s*[–\-]", re.M)


def _champ1_sections(pages: dict[int, str]) -> list[str]:
    text = "\n\n".join(pages[p] for p in CHAMP1_PAGES if p in pages)
    starts = [m.start() for m in QUESTION_RE.finditer(text)]
    return [text[a:b].strip() for a, b in zip(starts, starts[1:] + [len(text)])]


def _inject_contexts(text: str, block: dict, contexts: dict) -> str:
    boxes = []
    for cid in block.get("context_ids", []):
        if cid in HEADING_CONTEXTS or cid not in contexts:
            continue
        verbatim = contexts[cid]["text_verbatim"].strip()
        if _norm(verbatim)[:120] in _norm(text):
            continue  # the block physically contains it already
        paras = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", verbatim)]
        boxes.append("\n\n".join(p for p in paras if p))
    if not boxes:
        return text
    insert = "\n\n".join(boxes)
    pos = text.find("<table")
    if pos < 0:
        return f"{text}\n\n{insert}"
    return f"{text[:pos]}{insert}\n\n{text[pos:]}"


def _block_title(block: dict, fields: dict) -> str:
    field = block["field"][:2]
    return f"{GUIDE_TITLE} — {POP_LABEL.get(field, fields.get(block['field'], ''))} — {block['title']}"


def load_rfe_blocks(
    manifest_path: Path,
    pages_dir: Path,
    roles: tuple[str, ...] = ("work", "reference_context"),
) -> list[LoadedDocument]:
    """One LoadedDocument per manifest block whose role is in `roles`."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pages = _read_pages(Path(pages_dir))
    heading_ctx = _heading_context(pages)
    shared = {int(p): ids for p, ids in manifest.get("shared_pages", {}).items()}
    contexts = manifest.get("contexts", {})
    champ1 = _champ1_sections(pages)

    docs: list[LoadedDocument] = []
    for block in manifest["blocks"]:
        if block["role"] not in roles:
            continue
        bid, field = block["id"], block["field"][:2]

        if field == "01" and block.get("recommendation_ids"):
            pats = [_rec_pattern(r) for r in block["recommendation_ids"]]
            parts = [s for s in champ1 if any(p.search(s) for p in pats)]
            page_list = sorted(set(block["original_pages"]) | set(block.get("support_original_pages_on_demand", [])))
        else:
            page_list = list(block["original_pages"])
            parts = []
            for p in page_list:
                txt = pages.get(p, "")
                if p in shared and bid in shared[p]:
                    first, second = _split_shared(txt)
                    txt = first if shared[p].index(bid) == 0 else second
                parts.append(txt)
        body = "\n\n".join(x for x in parts if x).strip()

        # Prefix the CHAMP / PARTIE headings in force, unless the block already opens with them.
        champ, partie = heading_ctx.get(page_list[0], (None, None))
        if field == "01":
            champ, partie = next((h for h in H2_RE.findall(pages.get(15, "")) if "CHAMP 1" in h), champ), None
        # A block that opens on its own CHAMP title (02.01, 03.00) must not inherit the previous
        # champ; one opening on a PARTIE title keeps the champ but not the previous partie.
        head = body[:600]
        if re.search(r"^## CHAMP\s+\d", head, re.M):
            champ = partie = None
        elif re.search(r"^## PARTIE\s+\d", head, re.M):
            partie = None
        prefix = [h for h in (champ, partie) if h and h not in head]
        body = _inject_contexts(body, block, contexts)
        text = "\n\n".join(prefix + [body]).strip() + "\n"

        meta = DocumentMetadata(
            doc_id=f"{GUIDE_ID}__{bid}",
            title=_block_title(block, manifest.get("fields", {})),
            filename=f"guide_integral.pdf#p{page_list[0]}-{page_list[-1]}",
            md_path=str(pages_dir),
            sha256=manifest.get("source", {}).get("sha256", ""),
            landing_url=LANDING_URL,
            doc_type="RFE",
            raw_year=EFFECTIVE_YEAR,
            raw_discipline="Anesthesie",
            raw_subdomain="Infectiologie",
            effective_year=EFFECTIVE_YEAR,
            version_label=VERSION_LABEL,
            disciplines=["Anesthésie"],
            domains=["Infectiologie"],
            doc_role=ROLE_TO_DOC_ROLE.get(block["role"], "recommandation"),
            reco_family_id=f"fam_{GUIDE_ID}",
            topic_lineage="antibioprophylaxie",
            population_scope=POPULATION.get(field, "non_specifie"),
            setting_scope="programme",
            num_pages=len(page_list),
            char_count=len(text),
            table_count=text.count("<table"),
        )
        docs.append(LoadedDocument(metadata=meta, text=text))
    return docs
