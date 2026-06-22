from __future__ import annotations

import re
from collections import Counter

HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S+")
MD_TABLE_RE = re.compile(r"^\s*\|.*\|.*\|?\s*$")
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

# Tags HTML "inofensivas" que clean.py remove de forma segura.
INLINE_HTML_TAG_RE = re.compile(r"</?(?:sup|sub|span|div|p|br)[^>]*>", re.I)

# Tags de tabela HTML residuais: presença no cleaned indica falha de
# conversão — sinal grave para RAG pois polui chunks com markup.
HTML_TAG_RE = re.compile(r"</?[a-z][^>]*>", re.IGNORECASE)
HTML_TABLE_TAG_RE = re.compile(r"</?(?:table|tr|td|th|tbody|thead|tfoot|caption)[^>]*>", re.IGNORECASE)

ORDINAL_INDICATOR_RE = re.compile(r"[ªº]")
SUPERSCRIPT_DIGIT_RE = re.compile(r"[\u00b2\u00b3\u00b9\u2070\u2074-\u2079]")  # ²³¹⁰⁴⁵⁶⁷⁸⁹

# Usado para checar "palavras" isoladas
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
PAGE_NUMBER_RE = re.compile(r"^\s*(?:\d{1,4}|[ivxlcdm]{2,8})\s*$", re.I)
DOT_LEADER_RE = re.compile(r"(?:\.{3,}|…{2,}|\s\.?\s?){8,}")
JUNK_PUNCT_RE = re.compile(r"^\s*[.·•_\-–—=]{3,}\s*(?:\d+)?\s*$")
MULTISPACE_RE = re.compile(r"[ \t]{2,}")
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _repeat_short_lines(lines: list[str], max_len: int = 80) -> dict[str, int]:
    cleaned = [ln.strip() for ln in lines if 0 < len(ln.strip()) <= max_len]
    counts = Counter(cleaned)
    return {line: count for line, count in counts.items() if count >= 4}


def _analyze_markdown_tables(lines: list[str]) -> dict:
    """
    Verifica a integridade estrutural das pipe-tables markdown.
    Métricas determinísticas, sem dependência de LLM.
    """
    result = {
        "markdown_tables_found": 0,
        "markdown_tables_with_separator": 0,
        "markdown_tables_irregular_columns": 0,
        "markdown_tables_empty_header_cells": 0,
    }

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not TABLE_LINE_RE.match(line):
            i += 1
            continue

        block: list[str] = []
        while i < n and TABLE_LINE_RE.match(lines[i].strip()):
            block.append(lines[i].strip())
            i += 1

        if not block:
            continue

        result["markdown_tables_found"] += 1

        header = block[0]
        header_cells = [c.strip() for c in header.strip("|").split("|")]
        n_cols = len(header_cells)

        if any(c == "" for c in header_cells):
            result["markdown_tables_empty_header_cells"] += 1

        has_separator = len(block) > 1 and bool(MD_TABLE_SEP_RE.match(block[1]))
        if has_separator:
            result["markdown_tables_with_separator"] += 1

        body_start = 2 if has_separator else 1
        irregular = False
        for row in block[body_start:]:
            cells = [c.strip() for c in row.strip("|").split("|")]
            if len(cells) != n_cols:
                irregular = True
                break
        if irregular:
            result["markdown_tables_irregular_columns"] += 1

    return result


def analyze_text(text: str) -> dict:
    lines = text.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    repeated = _repeat_short_lines(lines)
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    no_space_chars = len(re.sub(r"\s+", "", text))

    table_metrics = _analyze_markdown_tables(lines)

    return {
        "chars": len(text),
        "chars_no_space": no_space_chars,
        "lines": len(lines),
        "non_empty_lines": len(non_empty),
        "empty_lines": len(lines) - len(non_empty),
        "words": len(words),
        "headings": sum(1 for ln in lines if HEADING_RE.match(ln)),
        "markdown_table_lines": sum(1 for ln in lines if MD_TABLE_RE.match(ln)),
        # Tags inline inofensivas (sup/sub/span/div/p/br):
        "html_tags": len(INLINE_HTML_TAG_RE.findall(text)),
        # Tags de tabela HTML residuais (sinal de falha de conversão):
        "html_table_tags": len(HTML_TABLE_TAG_RE.findall(text)),
        # Total combinado (para compatibilidade com código legado):
        "html_tags_total": len(HTML_TAG_RE.findall(text)),
        "html_tables": len(re.findall(r"<table\b", text, flags=re.I)),
        "duplicate_space_runs": len(MULTISPACE_RE.findall(text)),
        "invisible_chars": len(INVISIBLE_RE.findall(text)),
        "page_number_lines": sum(1 for ln in lines if PAGE_NUMBER_RE.match(ln.strip())),
        "dot_leader_lines": sum(1 for ln in lines if DOT_LEADER_RE.search(ln)),
        "junk_punct_lines": sum(1 for ln in lines if JUNK_PUNCT_RE.match(ln)),
        "repeated_short_lines_count": len(repeated),
        "top_repeated_short_lines": dict(sorted(repeated.items(), key=lambda x: x[1], reverse=True)[:30]),
        "ordinal_indicators": len(ORDINAL_INDICATOR_RE.findall(text)),
        "superscript_digits": len(SUPERSCRIPT_DIGIT_RE.findall(text)),
        **table_metrics,
    }


def noise_score(metrics: dict) -> float:
    """
    Score de ruído determinístico. Menor é melhor.

    - html_table_tags (residual de conversão falhada) penalizados com
      peso 5× — sinal grave para RAG.
    - html_tags (inline inofensivos) peso reduzido para 1.5×.
    - Penalidades por tabelas markdown com colunas irregulares ou
      headers vazios adicionadas para rastrear qualidade pós-conversão.
    """
    lines = max(metrics.get("lines", 0), 1)
    chars = max(metrics.get("chars", 0), 1)
    score = 0.0
    score += metrics.get("html_tags", 0) * 1.5
    score += metrics.get("html_table_tags", 0) * 5.0
    score += metrics.get("dot_leader_lines", 0) * 4.0
    score += metrics.get("junk_punct_lines", 0) * 3.0
    score += metrics.get("page_number_lines", 0) * 1.5
    
    # Empty lines are only noise if they significantly exceed the number of content lines.
    # In Markdown, a 1:1 ratio (empty:non-empty) is perfectly normal.
    empty_lines = metrics.get("empty_lines", 0)
    non_empty = metrics.get("non_empty_lines", 1)
    excess_empty = max(0, empty_lines - non_empty)
    score += (excess_empty / lines) * 100
    
    score += metrics.get("duplicate_space_runs", 0) / chars * 10000
    score += metrics.get("invisible_chars", 0) * 5.0
    score += metrics.get("markdown_tables_irregular_columns", 0) * 5.0
    score += metrics.get("markdown_tables_empty_header_cells", 0) * 2.0
    return round(score, 3)


def noise_score_normalized(metrics: dict) -> float:
    """Noise score normalizado para escala 0–1 (0 = limpo, 1 = muito ruidoso).

    Divide o noise_score absoluto por um máximo teórico baseado no
    tamanho do documento, tornando comparações cross-document válidas.

    O teto teórico é estimado como:
      max_noise = lines * 4.0 + chars / chars * 10000 + 100
    Na prática usamos uma fórmula simplificada proporcional ao tamanho.
    """
    raw = noise_score(metrics)
    lines = max(metrics.get("lines", 0), 1)
    chars = max(metrics.get("chars", 0), 1)
    # Estimativa do teto: se cada linha fosse junk/page_number + todas
    # as proporções de empty/space estivessem no máximo.
    max_estimate = (
        lines * 5.0      # pior caso: cada linha = junk_punct ou page_number
        + 100.0           # empty_lines / lines * 100 no pior caso
        + 10000.0         # duplicate_space_runs / chars * 10000 no pior caso
    )
    max_estimate = max(max_estimate, 1.0)
    return round(min(raw / max_estimate, 1.0), 6)
