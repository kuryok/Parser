from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .analyzer import analyze_text
from .clean import clean_text
from .normalize import normalize_text
from .quality import compare_quality
from .report import write_html_report
from .scoring import compute_aggregate_score, compare_parsers
from .structure import build_tree, flatten_nodes
from .table_recognize import convert_html_tables
from .ocr_cleanup import cleanup_ocr_text


def _safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")


def process_markdown(
    input_path: Path,
    *,
    parser: str,
    outdir: Path,
    source_name: str | None = None,
) -> dict:
    input_path = Path(input_path)
    source_name = source_name or _safe_stem(input_path)
    target_dir = outdir / parser / source_name
    target_dir.mkdir(parents=True, exist_ok=True)

    raw = input_path.read_text(encoding="utf-8", errors="replace")

    # 1. Normaliza caracteres e espaços.
    normalized, norm_stats = normalize_text(raw)

    # 2. Converte tabelas HTML → Markdown pipe-table.
    converted_md, table_stats_obj = convert_html_tables(normalized)
    table_stats = asdict(table_stats_obj)

    # 2.5. Corrige OCR genérico depois das tabelas convertidas.
    ocr_cleaned_md, ocr_stats = cleanup_ocr_text(converted_md)

    # failed_table_snippets não é JSON-serializável de forma limpa; já
    # está dentro do dict mas vamos manter.

    # Rastreabilidade: registra explicitamente o delta de chars que
    # a conversão de tabelas HTML→Markdown causou, eliminando a zona
    # cinzenta entre normalize e clean na auditoria.
    table_conversion_stats = {
        "input_chars": len(normalized),
        "output_chars": len(converted_md),
        "chars_delta": len(converted_md) - len(normalized),
    }

    # 3. Limpa o texto (opera sobre o Markdown com tabelas convertidas).
    cleaned, clean_stats = clean_text(ocr_cleaned_md)

    # 4. Estrutura em árvore + achata em lista de nodes.
    tree = build_tree(cleaned, source_file=input_path.name, parser=parser)
    flat_nodes = flatten_nodes(tree)
    structure_meta = tree.get("meta", {})

    # 5. Comparação de qualidade com todos os sinais disponíveis.
    quality = compare_quality(
        raw,
        normalized,
        cleaned,
        clean_stats=clean_stats,
        normalize_stats=norm_stats,
        table_stats=table_stats,
        table_conversion_stats=table_conversion_stats,
        structure_meta=structure_meta,
    )
    quality["table_stats"] = table_stats
    quality["table_conversion_stats"] = table_conversion_stats
    quality["structure_meta"] = structure_meta
    quality["ocr_cleanup_stats"] = ocr_stats

    # 6. Score agregado normalizado (0–100) para comparação de parsers.
    agg_score = compute_aggregate_score(quality, table_stats)

    # 7. Salva análise de conteúdo do texto raw.
    analysis = analyze_text(raw)

    # ── Arquivos de saída ────────────────────────────────────────────
    raw_file = target_dir / f"{source_name}.raw.md"
    normalized_file = target_dir / f"{source_name}.normalized.md"
    cleaned_file = target_dir / f"{source_name}.cleaned.md"
    tree_file = target_dir / f"{source_name}.tree.json"
    nodes_file = target_dir / f"{source_name}.nodes.json"
    analysis_file = target_dir / f"{source_name}.analysis.json"
    quality_file = target_dir / f"{source_name}.quality.json"
    score_file = target_dir / f"{source_name}.score.json"
    removed_file = target_dir / f"{source_name}.removed.json"
    report_file = target_dir / "report.html"

    raw_file.write_text(raw, encoding="utf-8")
    normalized_file.write_text(normalized, encoding="utf-8")
    cleaned_file.write_text(cleaned, encoding="utf-8")
    tree_file.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    nodes_file.write_text(json.dumps(flat_nodes, ensure_ascii=False, indent=2), encoding="utf-8")
    analysis_file.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    quality_file.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    score_file.write_text(json.dumps(agg_score, ensure_ascii=False, indent=2), encoding="utf-8")

    # Arquivo de auditoria: lista COMPLETA de linhas removidas pelo
    # clean_text (sem limite de exemplos), para validação humana antes
    # de confiar no cleaned.md como fonte para chunking/RAG.
    removed_audit = {
        "source": str(input_path),
        "parser": parser,
        "total_lines_removed": clean_stats.get("total_lines_removed", 0),
        "removed_lines": clean_stats.get("removed_lines", []),
    }
    removed_file.write_text(json.dumps(removed_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    write_html_report(
        report_file,
        title=f"Postprocess: {parser}/{source_name}",
        raw_md=raw_file,
        normalized_md=normalized_file,
        cleaned_md=cleaned_file,
        quality_json=quality_file,
        score=agg_score,
    )

    return {
        "parser": parser,
        "source_name": source_name,
        "input": str(input_path),
        "outdir": str(target_dir),
        "raw_md": str(raw_file),
        "normalized_md": str(normalized_file),
        "cleaned_md": str(cleaned_file),
        "tree_json": str(tree_file),
        "nodes_json": str(nodes_file),
        "analysis_json": str(analysis_file),
        "quality_json": str(quality_file),
        "score_json": str(score_file),
        "removed_json": str(removed_file),
        "report_html": str(report_file),
        "retention_chars_no_space": quality["retention"]["chars_no_space"],
        "noise_score_raw": quality["noise_score"]["raw"],
        "noise_score_cleaned": quality["noise_score"]["cleaned"],
        "aggregate_score": agg_score,
        "warnings": quality.get("warnings", []),
        "table_stats": table_stats,
        "structure_meta": structure_meta,
    }


def _iter_from_report(report_path: Path, parser: str | None) -> list[dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    results = data.get("results", [])
    selected = []
    for item in results:
        if item.get("status") != "ok":
            continue
        if parser and item.get("parser") != parser:
            continue
        md = item.get("markdown_file")
        if not md:
            continue
        selected.append(item)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pós-processamento determinístico de Markdown gerado por MinerU/Docling."
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Arquivo .md para processar.")
    group.add_argument(
        "--report",
        type=Path,
        help="output/report.json gerado pelo run_benchmark.py.",
    )
    ap.add_argument(
        "--parser",
        default="mineru",
        help="Nome do parser a processar/filtrar. Padrão: mineru.",
    )
    ap.add_argument(
        "--outdir",
        type=Path,
        default=Path("output/postprocess"),
        help="Diretório de saída. Padrão: output/postprocess.",
    )
    ap.add_argument("--source-name", default=None, help="Nome da pasta/arquivo base na saída.")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = []

    if args.input:
        summary.append(
            process_markdown(
                args.input,
                parser=args.parser,
                outdir=args.outdir,
                source_name=args.source_name,
            )
        )
    else:
        base = args.report.parent
        for item in _iter_from_report(args.report, args.parser):
            md = Path(item["markdown_file"])
            if not md.is_absolute():
                md = base.parent / md if not md.exists() else md
            if not md.exists():
                md2 = Path(item["markdown_file"])
                if md2.exists():
                    md = md2
            if not md.exists():
                print(f"[WARN] Markdown não encontrado: {item['markdown_file']}")
                continue
            src = Path(item.get("file", md.name)).stem.replace(" ", "_")
            summary.append(
                process_markdown(
                    md,
                    parser=item.get("parser", args.parser),
                    outdir=args.outdir,
                    source_name=src,
                )
            )

    # Ranking de parsers baseado nos scores agregados.
    parser_ranking = compare_parsers(summary)

    summary_out = {
        "documents": summary,
        "parser_ranking": parser_ranking,
        "recommended_parser": parser_ranking.get("winner"),
    }

    summary_file = args.outdir / "summary.json"
    summary_file.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK: {len(summary)} arquivo(s) processado(s).")
    print(f"Resumo: {summary_file}")
    if parser_ranking.get("winner"):
        print(f"Parser recomendado: {parser_ranking['winner']}")
        for r in parser_ranking["ranking"]:
            print(
                f"  [{r['rank']}] {r['parser']}: "
                f"média={r['mean_score']} mediana={r['median_score']} "
                f"({r['n_docs']} doc(s))"
            )


if __name__ == "__main__":
    main()
