from __future__ import annotations

import html
import json
from pathlib import Path


def _read(path: Path, limit: int = 120_000) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > limit:
        return text[:limit] + "\n\n...[TRUNCADO NO RELATÓRIO HTML]..."
    return text


def _badge(text: str, color: str) -> str:
    return (
        f'<span style="display:inline-block;padding:.2rem .5rem;border-radius:4px;'
        f'background:{color};color:#fff;font-weight:bold;font-size:.8rem;">'
        f"{html.escape(text)}</span>"
    )


def _warning_badge(msg: str) -> str:
    if msg.startswith("[CRITICO]"):
        color = "#c0392b"
        label = "CRÍTICO"
        body = msg[len("[CRITICO]"):].strip()
    elif msg.startswith("[ATENCAO]"):
        color = "#e67e22"
        label = "ATENÇÃO"
        body = msg[len("[ATENCAO]"):].strip()
    else:
        color = "#2980b9"
        label = "INFO"
        body = msg[len("[INFO]"):].strip() if msg.startswith("[INFO]") else msg
    return f"<li>{_badge(label, color)} {html.escape(body)}</li>"


def _grade_color(grade: str) -> str:
    return {"A": "#27ae60", "B": "#2ecc71", "C": "#f39c12", "D": "#e67e22", "F": "#c0392b"}.get(grade, "#7f8c8d")


def write_html_report(
    out_file: Path,
    *,
    title: str,
    raw_md: Path,
    normalized_md: Path,
    cleaned_md: Path,
    quality_json: Path,
    score: dict | None = None,
) -> None:
    quality = json.loads(quality_json.read_text(encoding="utf-8"))

    # ── Tabela de métricas principais ───────────────────────────────
    main_metrics = ["chars", "chars_no_space", "words", "lines", "empty_lines",
                    "html_tags", "html_table_tags", "page_number_lines", "junk_punct_lines"]
    metric_rows = "".join(
        f"<tr><td>{html.escape(k)}</td>"
        f"<td>{quality['raw'].get(k, '')}</td>"
        f"<td>{quality['normalized'].get(k, '')}</td>"
        f"<td>{quality['cleaned'].get(k, '')}</td>"
        f"<td>{quality['delta'].get(k, '')}</td></tr>"
        for k in main_metrics
    )

    # ── Tabela de integridade de tabelas markdown ────────────────────
    table_integrity_keys = [
        "markdown_tables_found", "markdown_tables_with_separator",
        "markdown_tables_irregular_columns", "markdown_tables_empty_header_cells",
    ]
    table_integrity_rows = "".join(
        f"<tr><td>{html.escape(k)}</td>"
        f"<td>{quality['raw'].get(k, '')}</td>"
        f"<td>{quality['cleaned'].get(k, '')}</td></tr>"
        for k in table_integrity_keys
    )

    # ── Score agregado ───────────────────────────────────────────────
    score_html = ""
    if score:
        grade = score.get("grade", "?")
        total = score.get("total", 0)
        grade_color = _grade_color(grade)
        comps = score.get("components", {})
        breakdown = score.get("breakdown", {})
        comp_rows = "".join(
            f"<tr><td>{html.escape(k)}</td>"
            f"<td>{round(comps.get(k, 0)*100, 1)}%</td>"
            f"<td>{score['weights'].get(k, 0)*100:.0f}%</td>"
            f"<td>{breakdown.get(k, 0):.1f} pts</td></tr>"
            for k in ["retention", "noise", "tables", "structure"]
        )
        score_html = f"""
<h2>Score Agregado</h2>
<div style="display:flex;align-items:center;gap:1.5rem;margin:1rem 0;">
  <div style="font-size:3rem;font-weight:bold;color:{grade_color};">{grade}</div>
  <div>
    <div style="font-size:1.5rem;font-weight:bold;">{total}/100</div>
    <div style="color:#666;font-size:.9rem;">Score de qualidade para RAG (maior é melhor)</div>
  </div>
</div>
<table>
  <thead><tr><th>Dimensão</th><th>Score</th><th>Peso</th><th>Contribuição</th></tr></thead>
  <tbody>{comp_rows}</tbody>
</table>"""

    # ── Table stats ──────────────────────────────────────────────────
    ts = quality.get("table_stats", {})
    table_stats_html = ""
    if ts:
        table_stats_html = f"""
<h3>Estatísticas de Conversão de Tabelas HTML</h3>
<ul>
  <li>Encontradas: <b>{ts.get('html_tables_found', 0)}</b></li>
  <li>Convertidas: <b>{ts.get('html_tables_converted', 0)}</b></li>
  <li>Falhas: <b>{ts.get('html_tables_failed', 0)}</b></li>
  <li>Com header multi-nível: <b>{ts.get('tables_with_multirow_header', 0)}</b></li>
  <li>Divididas em sub-tabelas: <b>{ts.get('tables_split_into_subtables', 0)}</b>
      → <b>{ts.get('subtables_emitted', 0)}</b> emitida(s)</li>
  <li>Reconstruções de header ambíguas: <b>{ts.get('ambiguous_header_reconstructions', 0)}</b></li>
</ul>"""
        if ts.get("failed_table_snippets"):
            snips = "".join(
                f"<pre>{html.escape(s)}</pre>" for s in ts["failed_table_snippets"]
            )
            table_stats_html += f"<details><summary>Snippets de tabelas falhadas</summary>{snips}</details>"

    # ── Structure meta ───────────────────────────────────────────────
    sm = quality.get("structure_meta", {})
    structure_html = ""
    if sm:
        structure_html = f"""
<h3>Integridade Estrutural</h3>
<ul>
  <li>Tabelas: <b>{sm.get('table_count', 0)}</b>
      &nbsp;|&nbsp; Com legenda: <b>{sm.get('tables_with_caption', 0)}</b>
      &nbsp;|&nbsp; Com notas de rodapé: <b>{sm.get('tables_with_footnotes', 0)}</b></li>
  <li>Headings duplicados: <b>{sm.get('duplicate_heading_groups', 0)}</b> grupo(s),
      <b>{sm.get('duplicate_heading_nodes', 0)}</b> nó(s)</li>
  <li>Linhas órfãs antes do 1º heading: <b>{sm.get('orphan_lines_before_first_heading', 0)}</b></li>
</ul>"""

    # ── Warnings ─────────────────────────────────────────────────────
    warnings = quality.get("warnings", [])
    if warnings:
        warning_items = "".join(_warning_badge(w) for w in warnings)
    else:
        warning_items = f"<li>{_badge('OK', '#27ae60')} Nenhum alerta crítico.</li>"

    # ── Retenção e noise ─────────────────────────────────────────────
    ret = quality.get("retention", {})
    ns = quality.get("noise_score", {})
    retention_html = (
        f"<p><b>Retenção chars sem espaço:</b> {ret.get('chars_no_space', '—')} "
        f"&nbsp;|&nbsp; <b>Retenção palavras:</b> {ret.get('words', '—')}</p>"
        f"<p><b>Noise score:</b> "
        f"raw={ns.get('raw', '—')} "
        f"| normalized={ns.get('normalized', '—')} "
        f"| cleaned={ns.get('cleaned', '—')}</p>"
    )

    # ── Clean stats: remoções ─────────────────────────────────────────
    cs = quality.get("clean_stats", {})
    removed_count = cs.get("total_lines_removed", 0)
    removed_html = f"<p><b>Linhas removidas pela limpeza:</b> {removed_count}</p>"
    removed_lines = cs.get("removed_lines", [])
    if removed_lines:
        sample = removed_lines[:50]
        rows = "".join(
            f"<tr><td>{item.get('line_index', '')}</td>"
            f"<td>{html.escape(item.get('reason', ''))}</td>"
            f"<td><code>{html.escape(item.get('text', ''))}</code></td>"
            f"<td>{item.get('occurrences', '')}</td></tr>"
            for item in sample
        )
        more = f"<p><i>... e mais {len(removed_lines)-50} linha(s). Ver arquivo .removed.json para auditoria completa.</i></p>" if len(removed_lines) > 50 else ""
        removed_html += f"""
<details>
  <summary>Detalhe das remoções (primeiras {len(sample)} de {removed_count})</summary>
  <table>
    <thead><tr><th>#Linha</th><th>Motivo</th><th>Texto</th><th>Ocorrências</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
  {more}
</details>"""

    doc = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 1.5rem; color: #222; }}
h1 {{ border-bottom: 2px solid #ddd; padding-bottom: .5rem; }}
h2 {{ margin-top: 2rem; }}
h3 {{ margin-top: 1.2rem; color: #444; }}
.grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }}
.col {{ border: 1px solid #ddd; border-radius: 8px; padding: .75rem; background: #fafafa; min-width: 0; }}
pre {{ white-space: pre-wrap; word-break: break-word; max-height: 650px; overflow: auto; background: white; border: 1px solid #eee; padding: .5rem; font-size: .82rem; }}
table {{ border-collapse: collapse; margin: .5rem 0; width: auto; }}
th, td {{ border: 1px solid #ddd; padding: .35rem .6rem; text-align: right; font-size: .88rem; }}
th:first-child, td:first-child {{ text-align: left; }}
ul {{ padding-left: 1.2rem; }}
li {{ margin: .3rem 0; line-height: 1.6; }}
.warn-box {{ background: #fdfaf3; border: 1px solid #e5c66a; padding: .75rem 1rem; border-radius: 6px; margin: .5rem 0; }}
details {{ margin: .5rem 0; }}
summary {{ cursor: pointer; font-weight: bold; color: #2980b9; }}
code {{ background: #f4f4f4; padding: .1rem .3rem; border-radius: 3px; font-size: .85rem; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>

{score_html}

<h2>Alertas de Qualidade</h2>
<div class="warn-box"><ul>{warning_items}</ul></div>

<h2>Métricas de Texto</h2>
<table>
  <thead><tr><th>Métrica</th><th>Raw</th><th>Normalized</th><th>Cleaned</th><th>Delta (cleaned-raw)</th></tr></thead>
  <tbody>{metric_rows}</tbody>
</table>
{retention_html}

<h2>Qualidade de Tabelas</h2>
{table_stats_html}
<h3>Integridade de Pipe-Tables Markdown</h3>
<table>
  <thead><tr><th>Métrica</th><th>Raw</th><th>Cleaned</th></tr></thead>
  <tbody>{table_integrity_rows}</tbody>
</table>
{structure_html}

<h2>Auditoria de Limpeza</h2>
{removed_html}

<h2>Comparação Visual (Raw / Normalized / Cleaned)</h2>
<div class="grid">
  <div class="col"><h3>Raw</h3><pre>{html.escape(_read(raw_md))}</pre></div>
  <div class="col"><h3>Normalized</h3><pre>{html.escape(_read(normalized_md))}</pre></div>
  <div class="col"><h3>Cleaned</h3><pre>{html.escape(_read(cleaned_md))}</pre></div>
</div>

</body>
</html>"""
    out_file.write_text(doc, encoding="utf-8", newline="\n")
