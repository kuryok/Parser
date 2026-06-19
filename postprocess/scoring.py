from __future__ import annotations

"""
Scoring agregado determinístico para comparação de parsers no pipeline RAG.

Princípio da versão refatorada:
- não punir duas vezes documentos com tabelas HTML bem convertidas;
- separar perda real de conteúdo de compressão estrutural HTML→Markdown;
- manter compatibilidade com o schema antigo (`total`, `grade`, `components`,
  `weights`, `breakdown`).
"""


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _linear(value: float, low: float, high: float) -> float:
    """Mapeia value para 0..1 usando low→0 e high→1."""
    if value >= high:
        return 1.0
    if value <= low:
        return 0.0
    return (value - low) / (high - low)


def _table_health(quality: dict, table_stats: dict | None = None) -> dict:
    th = quality.get("table_health")
    if isinstance(th, dict) and th:
        return th

    ts = table_stats or quality.get("table_stats", {}) or {}
    clean_m = quality.get("cleaned", {}) or {}
    found = int(ts.get("html_tables_found", 0) or 0)
    converted = int(ts.get("html_tables_converted", 0) or 0)
    failed = int(ts.get("html_tables_failed", 0) or 0)
    residual_tags = int(clean_m.get("html_table_tags", 0) or 0)
    irregular = int(clean_m.get("markdown_tables_irregular_columns", 0) or 0)
    empty_headers = int(clean_m.get("markdown_tables_empty_header_cells", 0) or 0)
    removed = len((quality.get("clean_stats", {}) or {}).get("removed_lines", []) or [])

    healthy = (
        found == converted
        and failed == 0
        and residual_tags == 0
        and irregular == 0
        and empty_headers == 0
    )
    return {
        "is_table_heavy": found > 0,
        "healthy_table_conversion": healthy,
        "table_volume_compression_expected": bool(found > 0 and healthy and removed == 0),
        "html_tables_found": found,
        "html_tables_converted": converted,
        "html_tables_failed": failed,
        "residual_html_table_tags": residual_tags,
        "markdown_tables_irregular_columns": irregular,
        "markdown_tables_empty_header_cells": empty_headers,
        "clean_removed_lines": removed,
    }


def score_retention(quality: dict) -> float:
    """Retenção/fidelidade de conteúdo: 0–1.

    Esta métrica agora é table-aware. Para documentos em que o MinerU entrega
    tabelas HTML extensas, a conversão para Markdown reduz muito chars/words.
    Isso não é perda real se:
    - todas as tabelas foram convertidas;
    - não restou HTML de tabela;
    - o Markdown não tem colunas irregulares/header vazio;
    - clean_text não removeu linhas.

    Nesses casos, a retenção volumétrica baixa vira sinal informativo, não
    derruba o score para zero.
    """
    cr = quality.get("content_retention", quality.get("retention", {})) or {}
    chars_ns = float(cr.get("chars_no_space", 1.0) or 0.0)
    words = float(cr.get("words", 1.0) or 0.0)

    # Score volumétrico clássico: rigoroso para documentos textuais.
    volume_score = (_linear(chars_ns, 0.70, 0.95) + _linear(words, 0.70, 0.95)) / 2

    cf = quality.get("content_fidelity", {}) or {}
    sentence_preservation = float(cf.get("sentence_preservation", 1.0) or 0.0)
    fidelity_score = _linear(sentence_preservation, 0.80, 0.97)

    th = _table_health(quality)
    clean_removed_lines = int(th.get("clean_removed_lines", 0) or 0)

    if th.get("table_volume_compression_expected"):
        # Piso seguro para table-heavy saudável. Ainda considera fidelity para
        # não mascarar remoção real quando sentence_preservation for muito baixa.
        table_aware_score = 0.88 + 0.12 * _clamp(fidelity_score)
        return _clamp(max(volume_score, table_aware_score))

    if clean_removed_lines > 0:
        # Se houve remoção real, não aplique piso; use o pior sinal com peso.
        return _clamp(volume_score * 0.70 + fidelity_score * 0.30)

    # Caso geral: combina volume e fidelidade, sem piso artificial.
    return _clamp(volume_score * 0.60 + fidelity_score * 0.40)


def score_noise(quality: dict, table_stats: dict | None = None) -> float:
    """Limpeza de ruído: 0–1."""
    ns = quality.get("noise_score", {}) or {}
    raw_noise = max(float(ns.get("raw", 0.0) or 0.0), 0.001)
    cleaned_noise = float(ns.get("cleaned", 0.0) or 0.0)

    reduction = _clamp(1.0 - cleaned_noise / raw_noise)

    clean_m = quality.get("cleaned", {}) or {}
    residual_table_tags = int(clean_m.get("html_table_tags", 0) or 0)
    generic_html_tags = int(clean_m.get("html_tags", 0) or 0)

    tag_penalty = _clamp(residual_table_tags * 0.05 + generic_html_tags * 0.01)
    return _clamp(reduction - tag_penalty)


def score_tables(quality: dict, table_stats: dict | None = None) -> float:
    """Qualidade de tabelas: 0–1."""
    ts = table_stats or quality.get("table_stats", {}) or {}
    found = int(ts.get("html_tables_found", 0) or 0)
    converted = int(ts.get("html_tables_converted", 0) or 0)
    ambiguous = int(ts.get("ambiguous_header_reconstructions", 0) or 0)

    if found == 0:
        return 1.0

    conversion_rate = converted / max(found, 1)

    clean_m = quality.get("cleaned", {}) or {}
    md_tables = max(int(clean_m.get("markdown_tables_found", 0) or 0), 1)
    irr_cols = int(clean_m.get("markdown_tables_irregular_columns", 0) or 0)
    empty_hdr = int(clean_m.get("markdown_tables_empty_header_cells", 0) or 0)
    residual_table_tags = int(clean_m.get("html_table_tags", 0) or 0)

    integrity = _clamp(1.0 - (irr_cols + empty_hdr * 0.5) / md_tables)
    residual_penalty = _clamp(residual_table_tags * 0.05)
    ambiguous_penalty = _clamp(ambiguous * 0.1)

    return _clamp(conversion_rate * 0.65 + integrity * 0.35 - ambiguous_penalty - residual_penalty)


def score_structure(quality: dict) -> float:
    """Integridade estrutural: 0–1.

    Caption ausente continua importando, mas em documento com tabelas saudáveis
    a ausência parcial de legenda costuma ser continuação de tabela física.
    Penalizamos menos quando a maioria das tabelas tem caption.
    """
    sm = quality.get("structure_meta", {}) or {}
    table_count = int(sm.get("table_count", 0) or 0)
    tables_with_caption = int(sm.get("tables_with_caption", 0) or 0)
    dup_groups = int(sm.get("duplicate_heading_groups", 0) or 0)
    orphan = int(sm.get("orphan_lines_before_first_heading", 0) or 0)

    if table_count > 0:
        caption_ratio = tables_with_caption / table_count
        if caption_ratio >= 0.70 and _table_health(quality).get("healthy_table_conversion"):
            caption_score = 0.90 + 0.10 * caption_ratio
        else:
            caption_score = caption_ratio
    else:
        caption_score = 1.0

    dup_penalty = _clamp(dup_groups * 0.1)
    orphan_penalty = 0.05 if orphan > 3 else 0.0

    return _clamp(caption_score - dup_penalty - orphan_penalty)


def compute_aggregate_score(
    quality: dict,
    table_stats: dict | None = None,
) -> dict:
    """Calcula score agregado 0–100 mantendo schema compatível."""
    weights = {
        "retention": 0.40,
        "noise": 0.30,
        "tables": 0.20,
        "structure": 0.10,
    }

    components = {
        "retention": score_retention(quality),
        "noise": score_noise(quality, table_stats),
        "tables": score_tables(quality, table_stats),
        "structure": score_structure(quality),
    }

    total = sum(components[k] * weights[k] for k in weights) * 100
    breakdown = {k: round(components[k] * weights[k] * 100, 2) for k in weights}

    if total >= 85:
        grade = "A"
    elif total >= 70:
        grade = "B"
    elif total >= 55:
        grade = "C"
    elif total >= 40:
        grade = "D"
    else:
        grade = "F"

    return {
        "total": round(total, 2),
        "grade": grade,
        "components": {k: round(v, 4) for k, v in components.items()},
        "weights": weights,
        "breakdown": breakdown,
        "diagnostics": {
            "retention_mode": (
                "table_aware" if _table_health(quality).get("table_volume_compression_expected") else "standard"
            ),
            "table_health": _table_health(quality, table_stats),
        },
    }


def compare_parsers(summaries: list[dict]) -> dict:
    """Agrupa summary.json por parser e retorna ranking por score médio."""
    from statistics import median, mean

    by_parser: dict[str, list[float]] = {}
    details: dict[str, list[dict]] = {}

    for item in summaries:
        parser = item.get("parser", "unknown")
        score = item.get("aggregate_score", {}).get("total")
        if score is None:
            continue
        by_parser.setdefault(parser, []).append(score)
        details.setdefault(parser, []).append(
            {
                "source_name": item.get("source_name"),
                "score": score,
                "grade": item.get("aggregate_score", {}).get("grade"),
                "warnings_count": len(item.get("warnings", [])),
            }
        )

    ranking = []
    for parser, scores in by_parser.items():
        ranking.append(
            {
                "parser": parser,
                "mean_score": round(mean(scores), 2),
                "median_score": round(median(scores), 2),
                "min_score": round(min(scores), 2),
                "max_score": round(max(scores), 2),
                "n_docs": len(scores),
                "documents": details[parser],
            }
        )

    ranking.sort(key=lambda x: x["mean_score"], reverse=True)
    for i, r in enumerate(ranking):
        r["rank"] = i + 1

    return {"ranking": ranking, "winner": ranking[0]["parser"] if ranking else None}
