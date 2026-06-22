from __future__ import annotations

import re
from collections import Counter

SUP_SUB_TAG_RE = re.compile(r"</?(?:sup|sub)[^>]*>", re.I)
GENERIC_SAFE_TAG_RE = re.compile(r"</?(?:span|div|p|br)[^>]*>", re.I)

# Linha contendo apenas um número de página (1-4 dígitos) OU numeral romano.
PAGE_NUMBER_RE = re.compile(r"^\s*(?:\d{1,4}|[ivxlcdm]{2,8})\s*$", re.I)

JUNK_PUNCT_RE = re.compile(r"^\s*[.·•_\-–—=]{3,}\s*(?:\d+)?\s*$")
DOT_LEADER_RE = re.compile(r"(?:\.{3,}|…{2,}|\s\.?\s?){8,}")
TOC_NOISE_RE = re.compile(r"\.{4,}\s*\d{1,4}\s*$")
BROKEN_HYPHEN_RE = re.compile(r"(?<=\w)-\n(?=\w)")
MULTI_BLANK_RE = re.compile(r"\n{3,}")

TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S+")
CODE_FENCE_RE = re.compile(r"^\s*(```|~~~)")
MARKDOWN_HR_RE = re.compile(r"^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-–—*+•]|\d+[.)])\s+\S+")
BLOCKQUOTE_RE = re.compile(r"^\s*>\s?\S+")
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
LETTER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
SENTENCE_PUNCT_RE = re.compile(r"[.!?:;。！？]$", re.UNICODE)

# Linhas de código/config/JSON que podem parecer repetição curta, mas são conteúdo.
STRUCTURAL_CODE_LINE_RE = re.compile(r"^\s*(?:[{}\[\]],?|[{}\[\]]+)\s*$")
JSON_KEY_RE = re.compile(r'^\s*["\']?[A-Za-z_][\w\-]*["\']?\s*:\s*.+')
ASSIGNMENT_RE = re.compile(r"^\s*[A-Za-z_][\w\-]*\s*=\s*(?:\{|\[|.+)")
ENDPOINT_RE = re.compile(r"^\s*(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/\S+", re.I)
URL_OR_PATH_RE = re.compile(r"(?:https?://|/api/|[A-Za-z]:\\|\\\\|\./|\.\./)")
TECH_TOKEN_RE = re.compile(r"\b(?:JWT|OAuth2|JSON|REST|API|RAG|SQL|HTTP|HTTPS|MQTT|Kafka|Redis|Qdrant|PostgreSQL|TimescaleDB|WebSocket|FastAPI|TypeScript)\b")

# Headings numerados de estrutura legal/normativa não devem ser rebaixados
# mesmo se o texto normalizado colidir após a remoção de dígitos em
# _norm_heading (ex.: "Artigo 1º" e "Artigo 2º" normalizam para o mesmo
# texto, mas são seções reais e distintas — rebaixá-las destrói a
# estrutura de chunking do documento).
LEGAL_NUMBERED_HEADING_RE = re.compile(
    r"^(art(?:igo)?\.?|cap[íi]tulo|t[íi]tulo|se[cç][ãa]o|subse[cç][ãa]o|"
    r"par[áa]grafo|inciso|al[íi]nea|anexo)\s*\d",
    re.I,
)


def _is_table_line(line: str) -> bool:
    return bool(TABLE_LINE_RE.match(line.strip()))


def _is_code_fence(line: str) -> bool:
    return bool(CODE_FENCE_RE.match(line))


def _is_markdown_hr(line: str) -> bool:
    return bool(MARKDOWN_HR_RE.match(line.strip()))


def _is_code_like_line(line: str) -> bool:
    """Protege código/config solto, mesmo sem fenced block.

    MinerU às vezes extrai JSON/YAML/env/config sem ``` fences. Remover linhas
    repetidas como `}` quebra esses blocos e prejudica RAG técnico.
    """
    s = line.strip()
    if not s:
        return False
    if STRUCTURAL_CODE_LINE_RE.match(s):
        return True
    if JSON_KEY_RE.match(s):
        return True
    if ASSIGNMENT_RE.match(s):
        return True
    if ENDPOINT_RE.match(s):
        return True
    if URL_OR_PATH_RE.search(s):
        return True
    if TECH_TOKEN_RE.search(s) and re.search(r"[:=/{}`\[\]()]", s):
        return True
    return False


def _is_informative_line(line: str) -> bool:
    """Retorna True para linhas que parecem conteúdo real.

    Regra conservadora: melhor manter ruído leve do que remover conteúdo útil,
    especialmente em documentos técnicos, código, JSON e tabelas.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if _is_table_line(stripped):
        return True
    if _is_markdown_hr(stripped):
        return True
    if HEADING_RE.match(stripped):
        return True
    if LIST_ITEM_RE.match(stripped):
        return True
    if BLOCKQUOTE_RE.match(stripped):
        return True
    if _is_code_like_line(stripped):
        return True

    words = WORD_RE.findall(stripped)
    has_letter = bool(LETTER_RE.search(stripped))

    # Frases longas/legíveis repetidas não são ruído por padrão.
    if has_letter and len(words) >= 4:
        return True
    if has_letter and len(stripped) >= 28 and SENTENCE_PUNCT_RE.search(stripped):
        return True
    return False


def _line_counts(lines: list[str], max_len: int = 80) -> Counter[str]:
    # Conta apenas candidatos realmente removíveis, não conteúdo protegido.
    return Counter(
        ln.strip()
        for ln in lines
        if 0 < len(ln.strip()) <= max_len and not _is_informative_line(ln)
    )


def _remove_repeated_short_lines(
    lines: list[str], min_count: int = 4, max_len: int = 80
) -> tuple[list[str], int, list[dict], int, list[dict]]:
    counts = _line_counts(lines, max_len=max_len)
    repeated = {line for line, count in counts.items() if count >= min_count}
    if not repeated:
        return lines, 0, [], 0, []

    out: list[str] = []
    removed = 0
    skipped = 0
    removed_lines: list[dict] = []
    skipped_lines: list[dict] = []

    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped:
            out.append(ln)
            continue

        if stripped in repeated:
            if _is_informative_line(stripped):
                skipped += 1
                skipped_lines.append({
                    "line_index": idx,
                    "text": stripped,
                    "occurrences": counts.get(stripped, 0),
                    "reason": "protected_repeated_line",
                })
                out.append(ln)
                continue
            removed += 1
            removed_lines.append({
                "line_index": idx,
                "text": stripped,
                "occurrences": counts[stripped],
            })
            continue

        out.append(ln)

    return out, removed, removed_lines, skipped, skipped_lines


def _protect_implicit_code_blocks(lines: list[str]) -> tuple[set[int], int]:
    """Marca blocos JSON/config soltos como protegidos.

    Não transforma o texto; apenas impede remoção por heurísticas de limpeza.
    """
    protected: set[int] = set()
    stack = 0
    blocks = 0

    for i, line in enumerate(lines):
        s = line.strip()

        starts_block = bool(
            STRUCTURAL_CODE_LINE_RE.match(s) and any(ch in s for ch in "{[")
            or ASSIGNMENT_RE.match(s)
            or (JSON_KEY_RE.match(s) and s.endswith(("{", "[")))
        )

        if stack > 0 or starts_block:
            protected.add(i)
            if starts_block and stack == 0:
                blocks += 1

            # Contagem simples e conservadora. Não precisa validar JSON perfeito.
            stack += s.count("{") + s.count("[")
            stack -= s.count("}") + s.count("]")
            if stack < 0:
                stack = 0

            # Evita proteger o resto do documento em caso de bloco mal extraído.
            if stack > 0 and len(protected) > 200:
                stack = 0

    return protected, blocks


from postprocess.pipeline_stage import PipelineStage

def clean_text(
    input_stage: PipelineStage | str,
    *,
    remove_repeated_short_lines: bool = True,
    remove_page_numbers: bool = True,
    remove_toc_noise: bool = False,
) -> tuple[PipelineStage, dict]:
    """Limpeza determinística, conservadora e segura para documentos técnicos.

    Blindagens principais:
    - não remove linhas de pipe-table Markdown;
    - não remove conteúdo dentro de fenced code blocks;
    - não remove blocos JSON/config soltos mesmo sem fences;
    - não remove `{`, `}`, `[`, `]` repetidos;
    - não remove bullets/listas/frases informativas repetidas;
    - não remove markdown horizontal rules (---, ***, ___);
    - mantém auditoria completa em removed_lines e skipped_lines.
    """
    if isinstance(input_stage, PipelineStage):
        assert input_stage.stage == "ocr_cleaned", f"Expected stage 'ocr_cleaned', got '{input_stage.stage}'"
        text = input_stage.text
    else:
        text = input_stage

    stats = {
        "input_chars": len(text),
        "removed_by_reason": {
            "sup_sub_tags": len(SUP_SUB_TAG_RE.findall(text)),
            "safe_html_tags": len(GENERIC_SAFE_TAG_RE.findall(text)),
            "page_number_lines": 0,
            "junk_punct_lines": 0,
            "toc_noise_lines": 0,
            "repeated_short_lines": 0,
            "extra_blank_blocks": 0,
            "broken_hyphen_joins": len(BROKEN_HYPHEN_RE.findall(text)),
        },
        "skipped_by_reason": {
            "code_fence_lines": 0,
            "implicit_code_block_lines": 0,
            "table_lines": 0,
            "markdown_hr_lines": 0,
            "protected_repeated_lines": 0,
        },
        "removed_lines": [],
        "skipped_lines": [],
        "implicit_code_blocks_detected": 0,
    }

    text = SUP_SUB_TAG_RE.sub("", text)
    text = GENERIC_SAFE_TAG_RE.sub("", text)
    text = BROKEN_HYPHEN_RE.sub("", text)

    lines = text.splitlines()
    implicit_code_lines, implicit_blocks = _protect_implicit_code_blocks(lines)
    stats["implicit_code_blocks_detected"] = implicit_blocks

    out: list[str] = []
    in_code_block = False

    for idx, ln in enumerate(lines):
        stripped = ln.strip()

        if _is_code_fence(stripped):
            in_code_block = not in_code_block
            stats["skipped_by_reason"]["code_fence_lines"] += 1
            out.append(ln.rstrip())
            continue

        if in_code_block:
            stats["skipped_by_reason"]["code_fence_lines"] += 1
            out.append(ln.rstrip())
            continue

        if idx in implicit_code_lines or _is_code_like_line(stripped):
            stats["skipped_by_reason"]["implicit_code_block_lines"] += 1
            out.append(ln.rstrip())
            continue

        if _is_table_line(stripped):
            stats["skipped_by_reason"]["table_lines"] += 1
            out.append(ln.rstrip())
            continue

        if _is_markdown_hr(stripped):
            stats["skipped_by_reason"]["markdown_hr_lines"] += 1
            out.append(ln.rstrip())
            continue

        if remove_page_numbers and PAGE_NUMBER_RE.match(stripped):
            stats["removed_by_reason"]["page_number_lines"] += 1
            stats["removed_lines"].append({"line_index": idx, "reason": "page_number_line", "text": stripped})
            continue

        if JUNK_PUNCT_RE.match(stripped):
            stats["removed_by_reason"]["junk_punct_lines"] += 1
            stats["removed_lines"].append({"line_index": idx, "reason": "junk_punct_line", "text": stripped})
            continue

        if remove_toc_noise and TOC_NOISE_RE.search(stripped):
            stats["removed_by_reason"]["toc_noise_lines"] += 1
            stats["removed_lines"].append({"line_index": idx, "reason": "toc_noise_line", "text": stripped})
            continue

        out.append(ln.rstrip())

    if remove_repeated_short_lines:
        out, removed, removed_repeated, skipped, skipped_repeated = _remove_repeated_short_lines(out)
        stats["removed_by_reason"]["repeated_short_lines"] = removed
        stats["skipped_by_reason"]["protected_repeated_lines"] = skipped
        for item in removed_repeated:
            stats["removed_lines"].append({
                "line_index": item["line_index"],
                "reason": "repeated_short_line",
                "text": item["text"],
                "occurrences": item["occurrences"],
            })
        stats["skipped_lines"].extend(skipped_repeated)

    # Downgrade de duplicate headings para texto normal (evita nós RAG fantasmas)
    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    
    def _norm_heading(t: str) -> str:
        t = t.strip().lower()
        t = re.sub(r"\d+", "", t)
        return re.sub(r"\s+", " ", t).strip()

    from collections import defaultdict
    heading_counts = defaultdict(int)
    for line in out:
        m = heading_re.match(line.strip())
        if m:
            heading_counts[_norm_heading(m.group(2))] += 1
            
    final_out = []
    for line in out:
        m = heading_re.match(line.strip())
        is_duplicate = bool(m and heading_counts[_norm_heading(m.group(2))] >= 2)
        is_legal_numbered = bool(m and LEGAL_NUMBERED_HEADING_RE.match(m.group(2).strip()))
        if is_duplicate and not is_legal_numbered:
            # Downgrade: remove os sustenidos, mantendo o texto (sem perder contexto)
            final_out.append(line.replace(m.group(1), "", 1).strip())
            stats["removed_by_reason"]["duplicate_headings"] = stats["removed_by_reason"].get("duplicate_headings", 0) + 1
        else:
            final_out.append(line)
            
    out = final_out

    text = "\n".join(out)
    before_blank = len(re.findall(r"\n{3,}", text))
    text = MULTI_BLANK_RE.sub("\n\n", text)
    stats["removed_by_reason"]["extra_blank_blocks"] = before_blank

    text = text.strip() + "\n"
    stats["output_chars"] = len(text)
    stats["chars_delta"] = stats["output_chars"] - stats["input_chars"]
    stats["total_lines_removed"] = len(stats["removed_lines"])
    stats["total_lines_skipped"] = len(stats["skipped_lines"])
    return PipelineStage(text=text, stage="cleaned"), stats
