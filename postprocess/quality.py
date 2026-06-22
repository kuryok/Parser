from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from difflib import SequenceMatcher

from .analyzer import analyze_text, noise_score, noise_score_normalized


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_html_table_blocks(text: str) -> str:
    """Remove blocos HTML <table>...</table> antes da fidelidade textual.

    A fidelidade por sentença deve avaliar o texto corrido. O conteúdo tabular
    já é validado por table_stats/table_health; comparar uma tabela HTML bruta
    contra uma pipe-table Markdown gera falso negativo.
    """
    return re.sub(r"<table\b[^>]*>.*?</table>", "\n", text, flags=re.IGNORECASE | re.DOTALL)


_MD_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_CODE_FENCE_RE = re.compile(r"^\s*```")


def _strip_markdown_table_lines(text: str) -> str:
    """Remove linhas de pipe-table Markdown do cálculo de fidelidade textual."""
    out: list[str] = []
    in_code = False
    for line in text.splitlines():
        if _CODE_FENCE_RE.match(line):
            in_code = not in_code
            out.append("")
            continue
        if not in_code and _MD_TABLE_LINE_RE.match(line):
            out.append("")
            continue
        out.append(line)
    return "\n".join(out)


def _prose_for_fidelity(text: str) -> str:
    """Prepara apenas prosa para cálculo de preservação de conteúdo.

    Remove tabelas HTML, pipe-tables Markdown e tags HTML soltas. Isso evita
    punir corretamente a conversão HTML→Markdown de tabelas.
    """
    text = html.unescape(text)
    text = _strip_html_table_blocks(text)
    text = _strip_markdown_table_lines(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\$[^$]{1,80}\$", " ", text)  # fórmulas curtas/ruído LaTeX inline
    return text


def _canonical_sentence(sentence: str) -> str:
    """Canonicaliza sentença para comparação tolerante a OCR leve.

    Não usa dicionário de domínio nem corrige palavras específicas. A ideia é
    reduzir falsos negativos causados por acento, apóstrofo OCR, hífen/traço,
    entidades HTML, espaços e pontuação leve.
    """
    s = html.unescape(sentence)
    s = s.lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    # Normalizações genéricas de ruído OCR/formatação.
    s = s.replace("º", "°")
    s = re.sub(r"[’‘`´']", "", s)
    s = re.sub(r"[–—−]", "-", s)
    s = re.sub(r"\ba\s*0\b", "ao", s)       # 4°a0 7° -> 4°ao 7°
    s = re.sub(r"(\d+)\s*°\s*(dia|dias)", r"\1°\2", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Remove marcação/lista/pontuação que não altera conteúdo.
    s = re.sub(r"^[#>\-\*\u2022\s]+", "", s)
    s = re.sub(r"[^a-z0-9°<>=%/,+.-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Para hash, removemos espaços/pontuação leve; mantemos dígitos, letras,
    # símbolos de dose/comparação e porcentagem.
    s = re.sub(r"[ .,:;!?()\[\]{}\"“”]", "", s)
    return s


def _split_sentences_for_fidelity(text: str) -> list[str]:
    """Segmenta prosa em sentenças úteis para fidelidade.

    Inclui bullets como sentenças independentes, pois notas de rodapé/listas
    são conteúdo importante em documentos técnicos.
    """
    text = _prose_for_fidelity(text)
    chunks: list[str] = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Remove prefixo de bullet/número, sem apagar o conteúdo.
        line = re.sub(r"^\s*[-–—*•]\s*", "", line)
        line = re.sub(r"^\s*\d+[.)]\s*", "", line)

        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            part = part.strip()
            canon = _canonical_sentence(part)
            # Ignora fragmentos curtos, mas preserva frases de notas/listas.
            if len(canon) >= 24:
                chunks.append(part)

    return chunks


def _sentence_hashes(text: str) -> set[str]:
    """Extrai hashes de sentenças canonicalizadas e table-aware."""
    hashes: set[str] = set()
    for sentence in _split_sentences_for_fidelity(text):
        canon = _canonical_sentence(sentence)
        if len(canon) >= 24:
            hashes.add(hashlib.md5(canon.encode("utf-8")).hexdigest())
    return hashes


def _compute_content_fidelity(raw: str, cleaned: str) -> dict:
    """Mede preservação de prosa com comparação tolerante a OCR leve.

    Diferente da versão estrita, esta rotina:
    - ignora blocos de tabela HTML no raw;
    - ignora pipe-tables Markdown no cleaned;
    - canonicaliza acentos, entidades, apóstrofos e pontuação leve;
    - usa similaridade textual como fallback quando o hash exato não casa.

    Isso reduz falso crítico quando o OCR cleanup melhora o texto, mas não
    remove conteúdo.
    """
    raw_sentences = _split_sentences_for_fidelity(raw)
    clean_sentences = _split_sentences_for_fidelity(cleaned)

    raw_canon = [_canonical_sentence(s) for s in raw_sentences]
    clean_canon = [_canonical_sentence(s) for s in clean_sentences]

    raw_canon = [s for s in raw_canon if len(s) >= 24]
    clean_canon = [s for s in clean_canon if len(s) >= 24]

    if not raw_canon:
        return {
            "sentence_preservation": 1.0,
            "raw_sentences": 0,
            "preserved_sentences": 0,
            "lost_sentences": 0,
            "method": "prose_table_aware_ocr_tolerant",
        }

    clean_set = set(clean_canon)
    preserved = 0
    fuzzy_preserved = 0
    lost_examples: list[str] = []

    # Limite simples para evitar custo alto em documentos enormes.
    # Ainda é determinístico e suficiente para auditoria de prosa.
    max_compare = 2500

    for idx, rs in enumerate(raw_canon):
        if rs in clean_set:
            preserved += 1
            continue

        matched = False
        if len(clean_canon) <= max_compare:
            # Threshold conservador: aceita correções leves de OCR/acento/espaço,
            # mas não considera frases totalmente diferentes como preservadas.
            best = 0.0
            for cs in clean_canon:
                # Poda rápida por tamanho.
                size_ratio = min(len(rs), len(cs)) / max(len(rs), len(cs), 1)
                if size_ratio < 0.55:
                    continue
                score = SequenceMatcher(None, rs, cs).ratio()
                if score > best:
                    best = score
                if score >= 0.86:
                    matched = True
                    break
            if matched:
                preserved += 1
                fuzzy_preserved += 1

        if not matched and len(lost_examples) < 10 and idx < len(raw_sentences):
            lost_examples.append(raw_sentences[idx][:240])

    lost = len(raw_canon) - preserved
    return {
        "sentence_preservation": round(preserved / len(raw_canon), 6),
        "raw_sentences": len(raw_canon),
        "preserved_sentences": preserved,
        "lost_sentences": lost,
        "fuzzy_preserved_sentences": fuzzy_preserved,
        "method": "prose_table_aware_ocr_tolerant",
        "lost_sentence_examples": lost_examples,
    }

# Tags HTML de tabela: <table>, </table>, <tr>, </tr>, <td ...>, </td>, <th>, </th>,
# <tbody>, </tbody>, <thead>, </thead>. Cada uma é markup, não conteúdo.
_TABLE_TAG_RE = re.compile(r"</?(?:table|tr|td|th|tbody|thead)\b[^>]*>", re.IGNORECASE)


def _estimate_table_tag_chars(text: str) -> int:
    """Estima quantos chars no texto são tags HTML de tabela (markup, não conteúdo).

    Usado para ajustar o denominador da retenção: tags como <table>,
    <tr>, <td rowspan="3"> ocupam chars que inflam o raw mas não são
    conteúdo real — removê-las é correto e não deve penalizar o score.
    """
    return sum(len(m.group(0)) for m in _TABLE_TAG_RE.finditer(text))


def _estimate_table_tag_words(text: str) -> int:
    """Estima quantas palavras no texto são tags HTML de tabela (markup, não conteúdo).

    Usado para ajustar o denominador da retenção: tags como <table>,
    <tr>, <td rowspan="3"> contêm palavras que inflam o raw mas não são
    conteúdo real — removê-las é correto e não deve penalizar o score de palavras.
    """
    total_words = 0
    for m in _TABLE_TAG_RE.finditer(text):
        total_words += len(re.findall(r"\w+", m.group(0)))
    return total_words




# ---------------------------------------------------------------------------
# Table-aware diagnostics
# ---------------------------------------------------------------------------

def _safe_div(num: float, den: float, default: float = 1.0) -> float:
    if den == 0:
        return default
    return num / den


def _table_health(raw_m: dict, clean_m: dict, table_stats: dict | None, clean_stats: dict | None) -> dict:
    """Resumo determinístico da saúde das tabelas pós-conversão.

    A ideia é separar duas coisas diferentes:
    - perda real de conteúdo;
    - compressão esperada ao trocar HTML verboso por pipe-table Markdown.
    """
    ts = table_stats or {}
    cs = clean_stats or {}
    found = int(ts.get("html_tables_found", 0) or 0)
    converted = int(ts.get("html_tables_converted", 0) or 0)
    failed = int(ts.get("html_tables_failed", 0) or 0)
    residual_tags = int(clean_m.get("html_table_tags", 0) or 0)
    irregular_md = int(clean_m.get("markdown_tables_irregular_columns", 0) or 0)
    empty_headers = int(clean_m.get("markdown_tables_empty_header_cells", 0) or 0)
    removed_lines = cs.get("removed_lines", []) or []

    clean_md_tables = int(clean_m.get("markdown_tables_found", 0) or 0)
    raw_html_table_tags = int(raw_m.get("html_table_tags", 0) or 0)

    conversion_rate = _safe_div(converted, found, default=1.0) if found else 1.0
    is_table_heavy = found > 0 or raw_html_table_tags >= 25
    healthy = (
        found == converted
        and failed == 0
        and residual_tags == 0
        and irregular_md == 0
        and empty_headers == 0
        and (clean_md_tables >= converted if found else True)
    )

    return {
        "is_table_heavy": is_table_heavy,
        "healthy_table_conversion": healthy,
        "conversion_rate": round(conversion_rate, 6),
        "html_tables_found": found,
        "html_tables_converted": converted,
        "html_tables_failed": failed,
        "residual_html_table_tags": residual_tags,
        "markdown_tables_found": clean_md_tables,
        "markdown_tables_irregular_columns": irregular_md,
        "markdown_tables_empty_header_cells": empty_headers,
        "clean_removed_lines": len(removed_lines),
        "table_volume_compression_expected": bool(is_table_heavy and healthy and len(removed_lines) == 0),
    }


def _retention_diagnostics(
    retention: dict,
    content_retention: dict,
    content_fidelity: dict,
    table_health: dict,
    table_conversion_stats: dict | None,
) -> dict:
    tcs = table_conversion_stats or {}
    input_chars = int(tcs.get("input_chars", 0) or 0)
    output_chars = int(tcs.get("output_chars", 0) or 0)
    chars_delta = int(tcs.get("chars_delta", output_chars - input_chars) or 0) if input_chars or output_chars else 0

    compression_ratio = None
    if input_chars > 0:
        compression_ratio = round(output_chars / input_chars, 6)

    raw_low = (
        content_retention.get("chars_no_space", 1.0) < 0.90
        or content_retention.get("words", 1.0) < 0.90
    )

    explained_by_tables = bool(
        raw_low
        and table_health.get("table_volume_compression_expected")
        and content_fidelity.get("sentence_preservation", 1.0) >= 0.75
    )

    severity = "ok"
    if raw_low:
        severity = "info" if explained_by_tables else "attention"
    if table_health.get("clean_removed_lines", 0) > 0 and raw_low:
        severity = "critical"

    return {
        "raw_volume_retention_low": raw_low,
        "explained_by_table_conversion": explained_by_tables,
        "severity": severity,
        "table_conversion_input_chars": input_chars,
        "table_conversion_output_chars": output_chars,
        "table_conversion_chars_delta": chars_delta,
        "table_conversion_compression_ratio": compression_ratio,
        "note": (
            "Baixa retenção volumétrica explicada por compressão HTML→Markdown. "
            "Não tratar como perda real sem falhas de tabela ou remoções do clean_text."
            if explained_by_tables else "Retenção deve ser auditada normalmente."
        ),
    }


def compare_quality(
    raw: str,
    normalized: str,
    cleaned: str,
    *,
    clean_stats: dict | None = None,
    normalize_stats: dict | None = None,
    table_stats: dict | None = None,
    table_conversion_stats: dict | None = None,
    structure_meta: dict | None = None,
) -> dict:
    """
    Compara a qualidade do texto nos três estágios (raw / normalized /
    cleaned) e retorna um dict com métricas, deltas, scores de ruído e
    warnings estruturados.

    Parâmetros adicionais:
    - table_stats: dict vindo de TableStats (saída de convert_html_tables).
    - table_conversion_stats: dict com input_chars/output_chars/chars_delta
      da conversão HTML→Markdown de tabelas.
    - structure_meta: meta do nó raiz da árvore (saída de build_tree),
      contendo contagens de caption/footnotes vinculadas a tabelas,
      headings duplicados etc.
    """
    raw_m = analyze_text(raw)
    norm_m = analyze_text(normalized)
    clean_m = analyze_text(cleaned)

    raw_no_space = max(raw_m["chars_no_space"], 1)
    clean_no_space = clean_m["chars_no_space"]

    # ── Retenção bruta (raw vs cleaned — para auditoria) ─────────────
    retention = {
        "chars": round(clean_m["chars"] / max(raw_m["chars"], 1), 6),
        "chars_no_space": round(clean_no_space / raw_no_space, 6),
        "words": round(clean_m["words"] / max(raw_m["words"], 1), 6),
        "lines": round(clean_m["lines"] / max(raw_m["lines"], 1), 6),
    }

    # ── Retenção ajustada (content_retention) ─────────────────────────
    # Usa o texto pós-normalização como baseline e desconta chars de
    # tags HTML de tabela que foram legitimamente removidos pela
    # conversão HTML→Markdown. Isso evita penalizar documentos cujas
    # tabelas foram bem convertidas (o caso mais importante para RAG).
    norm_no_space = max(norm_m["chars_no_space"], 1)
    norm_words = max(norm_m["words"], 1)

    # Chars e palavras de tags HTML de tabela no raw que não são conteúdo real:
    # cada tag (ex: <table>, </tr>, <td rowspan="3">) ocupa espaço que infla
    # o denominador da retenção. Descontamos do baseline.
    html_table_tag_chars = _estimate_table_tag_chars(raw)
    html_table_tag_words = _estimate_table_tag_words(raw)
    
    adjusted_no_space = max(norm_no_space - html_table_tag_chars, 1)
    adjusted_words = max(norm_words - html_table_tag_words, 1)

    content_retention = {
        "chars_no_space": round(clean_no_space / adjusted_no_space, 6),
        "words": round(clean_m["words"] / adjusted_words, 6),
        "baseline": "normalized_minus_html_table_tags",
        "html_table_tag_chars_discounted": html_table_tag_chars,
        "html_table_tag_words_discounted": html_table_tag_words,
    }

    content_fidelity = _compute_content_fidelity(raw, cleaned)
    table_health = _table_health(raw_m, clean_m, table_stats, clean_stats)
    retention_diagnostics = _retention_diagnostics(
        retention,
        content_retention,
        content_fidelity,
        table_health,
        table_conversion_stats,
    )

    result = {
        "raw": raw_m,
        "normalized": norm_m,
        "cleaned": clean_m,
        "retention": retention,
        "content_retention": content_retention,
        "retention_diagnostics": retention_diagnostics,
        "table_health": table_health,
        "content_fidelity": content_fidelity,
        "noise_score": {
            "raw": noise_score(raw_m),
            "normalized": noise_score(norm_m),
            "cleaned": noise_score(clean_m),
            "raw_normalized": noise_score_normalized(raw_m),
            "cleaned_normalized": noise_score_normalized(clean_m),
        },
        "delta": {
            "chars": clean_m["chars"] - raw_m["chars"],
            "chars_no_space": clean_m["chars_no_space"] - raw_m["chars_no_space"],
            "words": clean_m["words"] - raw_m["words"],
            "lines": clean_m["lines"] - raw_m["lines"],
            "empty_lines": clean_m["empty_lines"] - raw_m["empty_lines"],
            "html_tags": clean_m["html_tags"] - raw_m["html_tags"],
            "html_table_tags": clean_m["html_table_tags"] - raw_m["html_table_tags"],
            "page_number_lines": clean_m["page_number_lines"] - raw_m["page_number_lines"],
            "junk_punct_lines": clean_m["junk_punct_lines"] - raw_m["junk_punct_lines"],
        },
        "normalize_stats": normalize_stats or {},
        "clean_stats": clean_stats or {},
        "table_stats": table_stats or {},
        "table_conversion_stats": table_conversion_stats or {},
        "structure_meta": structure_meta or {},
        "warnings": [],
    }

    w = result["warnings"]

    # ── Retenção de conteúdo ─────────────────────────────────────────
    cs = clean_stats or {}
    has_real_removals = bool(cs.get("removed_lines"))
    cr = content_retention
    rd = retention_diagnostics

    # Em documentos com muitas tabelas, a conversão HTML→Markdown reduz
    # fortemente o volume. Isso é esperado quando todas as tabelas foram
    # convertidas, não sobrou HTML e o clean_text não removeu linhas.
    if rd.get("explained_by_table_conversion"):
        w.append(
            f"[INFO] Retenção volumétrica baixa explicada por conversão HTML→Markdown "
            f"(chars sem espaço={cr['chars_no_space']:.2%}, palavras={cr['words']:.2%}). "
            f"Tabelas saudáveis: {table_health.get('html_tables_converted', 0)}/"
            f"{table_health.get('html_tables_found', 0)} convertidas, "
            f"0 falhas, 0 tags HTML residuais, 0 colunas irregulares."
        )
    else:
        if cr["chars_no_space"] < 0.90:
            level = "[CRITICO]" if has_real_removals else "[ATENCAO]"
            w.append(
                f"{level} Baixa retenção ajustada de caracteres sem espaço: "
                f"{cr['chars_no_space']:.2%} "
                f"(limiar: 90%). Retenção bruta raw→cleaned: "
                f"{retention['chars_no_space']:.2%}."
            )
        word_ret = cr["words"]
        if word_ret < 0.90:
            if has_real_removals:
                level = "[CRITICO]"
                detail = "Revisar regras de remoção e o arquivo removed.json."
            else:
                level = "[ATENCAO]"
                detail = (
                    "Não há linhas removidas pelo clean_text, mas a perda volumétrica "
                    "não foi totalmente explicada por conversão saudável de tabelas. "
                    "Validar cleaned.md."
                )
            w.append(
                f"{level} Retenção ajustada de palavras: {word_ret:.2%} "
                f"(limiar: 90%). {detail}"
            )

    # ── Noise score ──────────────────────────────────────────────────
    ns = result["noise_score"]
    if ns["cleaned"] > ns["raw"]:
        w.append(
            f"[CRITICO] Noise score AUMENTOU após limpeza "
            f"(raw={ns['raw']}, cleaned={ns['cleaned']}). "
            f"Alguma regra de limpeza pode estar introduzindo ruído."
        )

    # ── Content fidelity (preservação de sentenças) ──────────────────
    cf = result.get("content_fidelity", {})
    sp = cf.get("sentence_preservation", 1.0)
    lost = cf.get("lost_sentences", 0)
    raw_sentences = cf.get("raw_sentences", 0)
    explained_by_tables = rd.get("explained_by_table_conversion", False)

    if raw_sentences > 0:
        healthy_no_removal = bool(
            table_health.get("healthy_table_conversion", False)
            and table_health.get("clean_removed_lines", 0) == 0
        )
        if sp < 0.80 and not healthy_no_removal:
            w.append(
                f"[CRITICO] Apenas {sp:.1%} das sentenças de prosa foram "
                f"preservadas no cleaned ({lost} sentença(s) perdida(s)). "
                f"Isso sugere remoção real de conteúdo."
            )
        elif sp < 0.80:
            w.append(
                f"[ATENCAO] {sp:.1%} das sentenças de prosa foram preservadas "
                f"({lost} não casaram). Como não houve remoção pelo clean_text e "
                f"as tabelas estão saudáveis, validar exemplos antes de tratar como perda real."
            )
        elif sp < 0.95 and (explained_by_tables or healthy_no_removal):
            w.append(
                f"[INFO] {sp:.1%} das sentenças de prosa foram preservadas "
                f"({lost} não casaram na comparação tolerante). Em documento table-heavy "
                f"ou com OCR cleanup, isso pode ser apenas reescrita/correção leve."
            )
        elif sp < 0.95:
            w.append(
                f"[ATENCAO] {sp:.1%} das sentenças de prosa foram preservadas "
                f"({lost} perdida(s)). Verificar exemplos em content_fidelity."
            )

    # ── Guarda de regressão: perda de classe de caractere ────────────
    # Detecta normalizações Unicode (NFKC e similares) que destroem
    # marcação semântica como indicadores ordinais PT-BR (ª/º) ou
    # superscripts matemáticos (²/³). Esses caracteres não devem diminuir
    # entre raw e cleaned — se diminuírem, é corrupção, não limpeza.
    raw_ordinals = raw_m.get("ordinal_indicators", 0)
    clean_ordinals = clean_m.get("ordinal_indicators", 0)
    if raw_ordinals > 0 and clean_ordinals < raw_ordinals:
        w.append(
            f"[CRITICO] Indicadores ordinais (ª/º) reduzidos de {raw_ordinals} "
            f"para {clean_ordinals} entre raw e cleaned. Possível normalização "
            f"Unicode destruindo marcação ordinal PT-BR (ex.: NFKC sem proteção)."
        )
    raw_super = raw_m.get("superscript_digits", 0)
    clean_super = clean_m.get("superscript_digits", 0)
    if raw_super > 0 and clean_super < raw_super:
        w.append(
            f"[CRITICO] Dígitos sobrescritos (², ³...) reduzidos de {raw_super} "
            f"para {clean_super} entre raw e cleaned. Possível perda de notação "
            f"científica/matemática (ex.: R², m²)."
        )

    # ── Tags HTML residuais de tabela ────────────────────────────────
    # html_table_tags no texto limpo indica que convert_html_tables
    # não conseguiu converter alguma tabela — ela ficou como HTML bruto
    # e vai poluir chunks de RAG com markup ilegível.
    residual_table_tags = clean_m.get("html_table_tags", 0)
    if residual_table_tags > 0:
        w.append(
            f"[CRITICO] {residual_table_tags} tag(s) HTML de tabela residual(is) "
            f"no texto limpo (table/tr/td/th). "
            f"Alguma tabela HTML não foi convertida para Markdown e permanece como HTML bruto. "
            f"Isso polui o índice vetorial do RAG."
        )

    # ── Integridade de tabelas markdown ─────────────────────────────
    irr = clean_m.get("markdown_tables_irregular_columns", 0)
    if irr > 0:
        w.append(
            f"[ATENCAO] {irr} tabela(s) markdown com número irregular de colunas "
            f"entre linhas. Isso pode indicar conversão de HTML malformado ou "
            f"tabelas que o parser não conseguiu alinhar corretamente."
        )
    empty_headers = clean_m.get("markdown_tables_empty_header_cells", 0)
    if empty_headers > 0:
        w.append(
            f"[ATENCAO] {empty_headers} tabela(s) com célula(s) de header vazia(s). "
            f"Headers incompletos dificultam a interpretação semântica dos dados "
            f"em retrieval por similaridade."
        )

    # ── Conversão de tabelas HTML ────────────────────────────────────
    ts = table_stats or {}
    failed = ts.get("html_tables_failed", 0)
    found = ts.get("html_tables_found", 0)
    if failed > 0:
        w.append(
            f"[CRITICO] {failed}/{found} tabela(s) HTML não convertida(s) para Markdown. "
            f"Verifique os snippets em 'failed_table_snippets' para diagnóstico."
        )
    ambiguous = ts.get("ambiguous_header_reconstructions", 0)
    if ambiguous > 0:
        w.append(
            f"[ATENCAO] {ambiguous} reconstrução(ões) ambígua(s) de header em "
            f"sub-tabela(s). O header do segundo bloco pode estar incompleto — "
            f"validar manualmente antes de usar em RAG."
        )

    # ── Remoções de clean.py ─────────────────────────────────────────
    removed_lines = cs.get("removed_lines", [])
    if removed_lines:
        reasons = {}
        for item in removed_lines:
            r = item.get("reason", "unknown")
            reasons[r] = reasons.get(r, 0) + 1
        w.append(
            f"[INFO] {len(removed_lines)} linha(s) removida(s) pela limpeza: "
            + ", ".join(f"{v}x {k}" for k, v in reasons.items())
            + ". Detalhe completo em 'removed_lines' do clean_stats."
        )

    # ── Vinculação de caption/footnotes a tabelas ────────────────────
    sm = structure_meta or {}
    tables_no_caption = sm.get("tables_without_caption", 0)
    tables_no_footnotes = sm.get("tables_without_footnotes", 0)
    table_count = sm.get("table_count", 0)
    healthy_tables = table_health.get("healthy_table_conversion", False)

    # Alguns PDFs possuem uma legenda para duas tabelas físicas seguidas
    # (ex.: continuação da Tabela 3). Sem metadado de caption herdada em
    # structure.py, isso deve ser alerta leve, não problema estrutural grave.
    caption_ratio = 1.0 - (tables_no_caption / table_count) if table_count else 1.0
    if table_count > 0 and tables_no_caption == table_count:
        w.append(
            f"[ATENCAO] Nenhuma das {table_count} tabela(s) possui legenda (caption) "
            f"vinculada. Tabelas sem legenda perdem contexto quando isoladas em chunks."
        )
    elif tables_no_caption > 0:
        level = "[INFO]" if healthy_tables and caption_ratio >= 0.70 else "[ATENCAO]"
        w.append(
            f"{level} {tables_no_caption}/{table_count} tabela(s) sem legenda vinculada. "
            f"Se forem tabelas de continuação, tratar depois em structure.py como caption herdada."
        )
    if table_count > 0 and tables_no_footnotes > 0:
        w.append(
            f"[INFO] {tables_no_footnotes}/{table_count} tabela(s) sem notas de rodapé "
            f"vinculadas. Pode ser normal se as notas se aplicam ao grupo como um todo."
        )

    # ── Headings duplicados ──────────────────────────────────────────
    dup_groups = sm.get("duplicate_heading_groups", 0)
    if dup_groups > 0:
        dup_nodes = sm.get("duplicate_heading_nodes", 0)
        w.append(
            f"[ATENCAO] {dup_groups} grupo(s) de heading duplicado(s) "
            f"({dup_nodes} nós afetados). Possível cabeçalho de página repetido "
            f"reconhecido como seção pelo parser — pode criar seções fantasma no índice."
        )

    # ── Orphan lines ─────────────────────────────────────────────────
    orphan = sm.get("orphan_lines_before_first_heading", 0)
    if orphan > 3:
        w.append(
            f"[INFO] {orphan} linha(s) antes do primeiro heading. "
            f"Conteúdo inicial sem contexto estrutural pode ser difícil de recuperar "
            f"em RAG sem metadados adicionais."
        )

    return result
