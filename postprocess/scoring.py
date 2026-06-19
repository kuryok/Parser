from __future__ import annotations


"""
Scoring agregado determinístico para comparação de parsers no pipeline RAG.

Princípio da versão refatorada:
- não punir duas vezes documentos com tabelas HTML bem convertidas;
- separar perda real de conteúdo de compressão estrutural HTML→Markdown;
- manter compatibilidade com o schema antigo (`total`, `grade`, `components`,
  `weights`, `breakdown`);
- ajustar pesos automaticamente ao perfil do documento (text_heavy /
  table_heavy / balanced) para que o score reflita o que realmente importa
  para RAG naquele tipo de documento.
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


# ---------------------------------------------------------------------------
# Perfil do documento — inferência automática
# ---------------------------------------------------------------------------

_PROFILE_WEIGHTS: dict[str, dict[str, float]] = {
    # Documento sem tabelas ou com pouquíssimas: texto é tudo.
    # Penalizar tabelas ausentes seria ruído — damos mais peso à retenção.
    "text_heavy": {
        "retention":  0.50,
        "noise":      0.30,
        "tables":     0.10,
        "structure":  0.10,
    },
    # Documento dominado por tabelas HTML/Markdown:
    # a conversão correta das tabelas é crítica para RAG.
    "table_heavy": {
        "retention":  0.30,
        "noise":      0.25,
        "tables":     0.35,
        "structure":  0.10,
    },
    # Caso geral — mantém os pesos anteriores para não mudar comportamento
    # em documentos mistos onde nenhum critério domina claramente.
    "balanced": {
        "retention":  0.40,
        "noise":      0.30,
        "tables":     0.20,
        "structure":  0.10,
    },
}

# Limiares para classificação
_TABLE_HEAVY_HTML_MIN   = 5    # nº de tabelas HTML encontradas
_TABLE_HEAVY_MD_MIN     = 4    # nº de pipe-tables Markdown encontradas
_TABLE_HEAVY_RATIO_MIN  = 0.08 # proporção de linhas de tabela no texto limpo
_TEXT_HEAVY_MAX_TABLES  = 1    # máximo de tabelas para considerar "text_heavy"


def _infer_doc_profile(quality: dict, table_stats: dict | None = None) -> tuple[str, dict]:
    """Classifica o documento em 'text_heavy', 'table_heavy' ou 'balanced'.

    Usa apenas sinais já disponíveis no dict de quality — sem custo adicional.
    Retorna (perfil, sinais_usados) para auditoria no campo `diagnostics`.

    Critérios:
      table_heavy — qualquer um dos abaixo:
        - html_tables_found >= _TABLE_HEAVY_HTML_MIN
        - markdown_tables_found >= _TABLE_HEAVY_MD_MIN
        - is_table_heavy e table_volume_compression_expected (muitas tabelas
          que foram comprimidas HTML→MD — sinal forte de documento tabular)
        - proporção de linhas de tabela no texto limpo >= _TABLE_HEAVY_RATIO_MIN

      text_heavy — todos os abaixo:
        - html_tables_found <= _TEXT_HEAVY_MAX_TABLES
        - markdown_tables_found <= _TEXT_HEAVY_MAX_TABLES
        - not is_table_heavy

      balanced — qualquer outro caso
    """
    th = _table_health(quality, table_stats)
    ts = table_stats or quality.get("table_stats", {}) or {}
    clean_m = quality.get("cleaned", {}) or {}

    html_found   = int(th.get("html_tables_found", 0) or 0)
    md_found     = int(clean_m.get("markdown_tables_found", 0) or 0)
    is_th        = bool(th.get("is_table_heavy", False))
    compression  = bool(th.get("table_volume_compression_expected", False))

    # Proporção de linhas de tabela no texto limpo
    total_lines  = max(int(clean_m.get("lines", 1) or 1), 1)
    table_lines  = int(clean_m.get("markdown_table_lines", 0) or 0)
    # fallback: contar pipe-tables encontradas × linhas médias por tabela (estimativa conservadora)
    if table_lines == 0 and md_found > 0:
        table_lines = md_found * 4  # estimativa mínima de 4 linhas por tabela
    table_ratio  = table_lines / total_lines

    signals = {
        "html_tables_found":    html_found,
        "markdown_tables_found": md_found,
        "is_table_heavy":       is_th,
        "table_volume_compression_expected": compression,
        "table_line_ratio":     round(table_ratio, 4),
        "total_lines":          total_lines,
    }

    # Classificação table_heavy
    table_heavy_reasons: list[str] = []
    if html_found >= _TABLE_HEAVY_HTML_MIN:
        table_heavy_reasons.append(f"html_tables_found={html_found}>={_TABLE_HEAVY_HTML_MIN}")
    if md_found >= _TABLE_HEAVY_MD_MIN:
        table_heavy_reasons.append(f"markdown_tables_found={md_found}>={_TABLE_HEAVY_MD_MIN}")
    if is_th and compression:
        table_heavy_reasons.append("is_table_heavy+table_volume_compression_expected")
    if table_ratio >= _TABLE_HEAVY_RATIO_MIN:
        table_heavy_reasons.append(f"table_line_ratio={table_ratio:.3f}>={_TABLE_HEAVY_RATIO_MIN}")

    if table_heavy_reasons:
        signals["profile_reasons"] = table_heavy_reasons
        return "table_heavy", signals

    # Classificação text_heavy
    if (
        html_found <= _TEXT_HEAVY_MAX_TABLES
        and md_found <= _TEXT_HEAVY_MAX_TABLES
        and not is_th
    ):
        signals["profile_reasons"] = ["no_significant_tables"]
        return "text_heavy", signals

    signals["profile_reasons"] = ["mixed_content"]
    return "balanced", signals


# ---------------------------------------------------------------------------
# Componentes de score individuais
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Score agregado
# ---------------------------------------------------------------------------

def compute_aggregate_score(
    quality: dict,
    table_stats: dict | None = None,
) -> dict:
    """Calcula score agregado 0–100 com pesos dinâmicos por perfil de documento.

    O perfil é inferido automaticamente a partir dos sinais do quality dict:
      - text_heavy  → documentos sem tabelas expressivas (leis, contratos, prosa)
      - table_heavy → documentos dominados por tabelas HTML/Markdown
      - balanced    → caso geral / misto

    O schema de saída é compatível com versões anteriores: `total`, `grade`,
    `components`, `weights`, `breakdown`. O campo `diagnostics` é enriquecido
    com `doc_profile` e `profile_signals` para auditabilidade.
    """
    profile, profile_signals = _infer_doc_profile(quality, table_stats)
    weights = _PROFILE_WEIGHTS[profile]

    components = {
        "retention":  score_retention(quality),
        "noise":      score_noise(quality, table_stats),
        "tables":     score_tables(quality, table_stats),
        "structure":  score_structure(quality),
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
        "total":      round(total, 2),
        "grade":      grade,
        "components": {k: round(v, 4) for k, v in components.items()},
        "weights":    weights,
        "breakdown":  breakdown,
        "diagnostics": {
            "doc_profile":    profile,
            "profile_signals": profile_signals,
            "retention_mode": (
                "table_aware"
                if _table_health(quality).get("table_volume_compression_expected")
                else "standard"
            ),
            "table_health":   _table_health(quality, table_stats),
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
                "source_name":    item.get("source_name"),
                "score":          score,
                "grade":          item.get("aggregate_score", {}).get("grade"),
                "doc_profile":    item.get("aggregate_score", {}).get("diagnostics", {}).get("doc_profile"),
                "warnings_count": len(item.get("warnings", [])),
            }
        )

    ranking = []
    for parser, scores in by_parser.items():
        ranking.append(
            {
                "parser":       parser,
                "mean_score":   round(mean(scores), 2),
                "median_score": round(median(scores), 2),
                "min_score":    round(min(scores), 2),
                "max_score":    round(max(scores), 2),
                "n_docs":       len(scores),
                "documents":    details[parser],
            }
        )

    ranking.sort(key=lambda x: x["mean_score"], reverse=True)
    for i, r in enumerate(ranking):
        r["rank"] = i + 1

    return {"ranking": ranking, "winner": ranking[0]["parser"] if ranking else None}
