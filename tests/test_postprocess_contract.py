"""
Testes contratuais mínimos para o pipeline de pós-processamento.

Valida regressões nos módulos críticos:
- table.py: conversão HTML → Markdown pipe-table
- normalize.py: proteção de <table> + detecção de ligatura
- quality.py: content_retention e content_fidelity
- scoring.py: interpolação linear contínua

Rodar com:
    python -m pytest tests/test_postprocess_contract.py -v
    ou
    python tests/test_postprocess_contract.py
"""
from __future__ import annotations

import sys
import os

# Garante que o diretório raiz do projeto esteja no sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.table_recognize import convert_html_tables
from postprocess.normalize import normalize_text, _detect_ligature_errors
from postprocess.quality import compare_quality, _compute_content_fidelity, _estimate_table_tag_chars
from postprocess.scoring import score_retention, compute_aggregate_score
from postprocess.analyzer import noise_score, noise_score_normalized


# ───────────────────────────────────────────────────────────────────
# Tabelas HTML de referência para testes
# ───────────────────────────────────────────────────────────────────

SIMPLE_TABLE_HTML = """
<table>
<tr><th>Nome</th><th>Idade</th><th>Cidade</th></tr>
<tr><td>Ana</td><td>30</td><td>São Paulo</td></tr>
<tr><td>Carlos</td><td>25</td><td>Rio</td></tr>
</table>
"""

MULTIROW_HEADER_HTML = """
<table>
<tr><th rowspan="2">País</th><th colspan="2">Dados</th></tr>
<tr><th>População</th><th>PIB</th></tr>
<tr><td>Brasil</td><td>212M</td><td>1.8T</td></tr>
<tr><td>Portugal</td><td>10M</td><td>0.2T</td></tr>
</table>
"""

COLSPAN_TABLE_HTML = """
<table>
<tr><th>A</th><th>B</th><th>C</th></tr>
<tr><td colspan="2">AB merged</td><td>C1</td></tr>
<tr><td>A2</td><td>B2</td><td>C2</td></tr>
</table>
"""

NESTED_TABLE_HTML = """
Texto antes.

<table>
<tr><th>X</th><th>Y</th></tr>
<tr><td>1</td><td>2</td></tr>
</table>

Texto depois.
"""


# ───────────────────────────────────────────────────────────────────
# Testes de table.py
# ───────────────────────────────────────────────────────────────────

def test_simple_table_conversion():
    """Tabela HTML simples deve virar pipe-table com 3 colunas."""
    result_stage, stats = convert_html_tables(SIMPLE_TABLE_HTML)
    result = result_stage.text
    assert stats.html_tables_found == 1
    assert stats.html_tables_converted == 1
    assert stats.html_tables_failed == 0
    # Deve ter pipe-table no resultado
    assert "| Nome |" in result or "| Nome|" in result
    assert "<table" not in result.lower()
    print("  [OK] test_simple_table_conversion")


def test_multirow_header_conversion():
    """Tabela com rowspan/colspan no header deve ser convertida."""
    result_stage, stats = convert_html_tables(MULTIROW_HEADER_HTML)
    result = result_stage.text
    assert stats.html_tables_found == 1
    assert stats.html_tables_converted == 1
    assert "<table" not in result.lower()
    print("  [OK] test_multirow_header_conversion")


def test_colspan_conversion():
    """Tabela com colspan deve ser convertida sem falha."""
    result_stage, stats = convert_html_tables(COLSPAN_TABLE_HTML)
    result = result_stage.text
    assert stats.html_tables_found == 1
    assert stats.html_tables_converted == 1
    assert stats.html_tables_failed == 0
    assert "<table" not in result.lower()
    print("  [OK] test_colspan_conversion")


def test_surrounding_text_preserved():
    """Texto antes e depois da tabela deve ser preservado."""
    result_stage, stats = convert_html_tables(NESTED_TABLE_HTML)
    result = result_stage.text
    assert "Texto antes." in result
    assert "Texto depois." in result
    assert stats.html_tables_converted == 1
    print("  [OK] test_surrounding_text_preserved")


# ───────────────────────────────────────────────────────────────────
# Testes de normalize.py
# ───────────────────────────────────────────────────────────────────

def test_table_block_space_protection():
    """Espaços dentro de <table> NÃO devem ser colapsados."""
    text = 'Texto  com   espaços.\n<table><tr><td>Dado  com   espaços</td></tr></table>\nOutro  texto.'
    result_stage, stats = normalize_text(text)
    result = result_stage.text
    # Fora da tabela: espaços devem ser colapsados
    assert "Texto com espaços." in result
    # Dentro da tabela: espaços mantidos
    assert "Dado  com   espaços" in result
    print("  [OK] test_table_block_space_protection")


def test_ligature_detection():
    """Erros de OCR de ligatura devem ser detectados."""
    text = "A conrmação do diagnóstico e a especíca do tratamento."
    errors = _detect_ligature_errors(text)
    assert errors["ligature_errors_found"] >= 2
    originals = [e["original"] for e in errors["ligature_errors"]]
    assert "conrmação" in originals
    assert "especíca" in originals
    print("  [OK] test_ligature_detection")


def test_ligature_detection_clean_text():
    """Texto sem erros de ligatura não deve gerar falsos positivos."""
    text = "A confirmação do diagnóstico foi positiva."
    errors = _detect_ligature_errors(text)
    assert errors["ligature_errors_found"] == 0
    print("  [OK] test_ligature_detection_clean_text")


# ───────────────────────────────────────────────────────────────────
# Testes de quality.py
# ───────────────────────────────────────────────────────────────────

def test_content_fidelity_preserved():
    """Texto que mantém as mesmas sentenças deve ter fidelity ~1.0."""
    raw = "Esta é a primeira sentença. E esta é a segunda sentença longa o bastante."
    cleaned = "Esta é a primeira sentença. E esta é a segunda sentença longa o bastante."
    fidelity = _compute_content_fidelity(raw, cleaned)
    assert fidelity["sentence_preservation"] == 1.0
    assert fidelity["lost_sentences"] == 0
    print("  [OK] test_content_fidelity_preserved")


def test_content_fidelity_lost():
    """Texto com sentença removida deve ter fidelity < 1.0."""
    raw = "Esta é uma sentença longa o suficiente para contar. E esta é outra sentença muito importante."
    cleaned = "Esta é uma sentença longa o suficiente para contar."
    fidelity = _compute_content_fidelity(raw, cleaned)
    assert fidelity["sentence_preservation"] < 1.0
    assert fidelity["lost_sentences"] >= 1
    print("  [OK] test_content_fidelity_lost")


def test_estimate_table_tag_chars():
    """Tags HTML de tabela devem ser contabilizadas corretamente."""
    text = "<table><tr><td>Dados</td></tr></table>"
    chars = _estimate_table_tag_chars(text)
    # <table> + <tr> + <td> + </td> + </tr> + </table> = tags
    assert chars > 0
    # O texto "Dados" NÃO é uma tag
    assert chars < len(text)
    print("  [OK] test_estimate_table_tag_chars")


def test_content_retention_in_quality():
    """compare_quality deve incluir content_retention e content_fidelity."""
    raw = "<table><tr><th>A</th></tr><tr><td>1</td></tr></table> Texto normal aqui para ter conteúdo suficiente."
    normalized = raw  # simplificação
    cleaned = "| A |\n| --- |\n| 1 |\n\nTexto normal aqui para ter conteúdo suficiente."
    result = compare_quality(raw, normalized, cleaned)
    assert "content_retention" in result
    assert "content_fidelity" in result
    assert "sentence_preservation" in result["content_fidelity"]
    print("  [OK] test_content_retention_in_quality")


# ───────────────────────────────────────────────────────────────────
# Testes de scoring.py
# ───────────────────────────────────────────────────────────────────

def test_score_retention_linear():
    """Score de retenção deve usar interpolação linear contínua."""
    # 95% → 1.0
    quality_high = {
        "content_retention": {"chars_no_space": 0.96, "words": 0.96},
        "content_fidelity": {"sentence_preservation": 1.0}
    }
    assert score_retention(quality_high) == 1.0

    # 70% → 0.0
    quality_low = {
        "content_retention": {"chars_no_space": 0.70, "words": 0.70},
        "content_fidelity": {"sentence_preservation": 0.80}
    }
    assert score_retention(quality_low) == 0.0

    # 82.5% → 0.5
    quality_mid = {
        "content_retention": {"chars_no_space": 0.825, "words": 0.825},
        "content_fidelity": {"sentence_preservation": 0.885}
    }
    mid = score_retention(quality_mid)
    assert 0.45 <= mid <= 0.55, f"Expected ~0.5, got {mid}"

    print("  [OK] test_score_retention_linear")


def test_aggregate_score_no_tables():
    """Documento sem tabelas deve ter score neutro (não quebrar)."""
    quality = {
        "content_retention": {"chars_no_space": 0.98, "words": 0.97},
        "retention": {"chars_no_space": 0.98, "words": 0.97},
        "noise_score": {"raw": 50.0, "normalized": 40.0, "cleaned": 5.0},
        "cleaned": {
            "html_table_tags": 0,
            "markdown_tables_found": 0,
            "markdown_tables_irregular_columns": 0,
            "markdown_tables_empty_header_cells": 0,
        },
        "structure_meta": {
            "table_count": 0,
            "tables_with_caption": 0,
            "duplicate_heading_groups": 0,
        },
    }
    result = compute_aggregate_score(quality, table_stats={"html_tables_found": 0})
    assert result["total"] > 0
    assert result["grade"] in ("A", "B", "C", "D", "F")
    assert result["components"]["tables"] == 1.0  # neutro sem tabelas
    print("  [OK] test_aggregate_score_no_tables")


# ───────────────────────────────────────────────────────────────────
# Testes de analyzer.py
# ───────────────────────────────────────────────────────────────────

def test_noise_score_normalized_range():
    """noise_score_normalized deve estar entre 0 e 1."""
    metrics = {
        "chars": 1000,
        "lines": 20,
        "html_tags": 5,
        "html_table_tags": 0,
        "dot_leader_lines": 0,
        "junk_punct_lines": 0,
        "page_number_lines": 0,
        "empty_lines": 3,
        "duplicate_space_runs": 2,
        "invisible_chars": 0,
        "markdown_tables_irregular_columns": 0,
        "markdown_tables_empty_header_cells": 0,
    }
    raw = noise_score(metrics)
    normalized = noise_score_normalized(metrics)
    assert 0.0 <= normalized <= 1.0, f"Expected 0-1, got {normalized}"
    assert raw >= 0.0
    print("  [OK] test_noise_score_normalized_range")


# ───────────────────────────────────────────────────────────────────
# Runner
# ───────────────────────────────────────────────────────────────────

def main():
    tests = [fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    passed = 0
    failed = 0

    print(f"\n{'='*60}")
    print(f"  Testes contratuais do pipeline de pós-processamento")
    print(f"  {len(tests)} teste(s) encontrado(s)")
    print(f"{'='*60}\n")

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__}: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Resultado: {passed} passou, {failed} falhou")
    print(f"{'='*60}\n")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
