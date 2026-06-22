from __future__ import annotations

import argparse
import json
import os
import concurrent.futures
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
from .ocr_cleanup import cleanup_ocr_text, CleanupOptions
from .pipeline_stage import PipelineStage


from .normalize import OCR_CORRECTION_RULES
from .domain_patches.malaria import decode_pdf_cipher, MALARIA_OCR_RULES
if MALARIA_OCR_RULES[0] not in OCR_CORRECTION_RULES:
    OCR_CORRECTION_RULES.extend(MALARIA_OCR_RULES)

from .table_recognize import TABLE_REPAIR_HOOKS
from .domain_patches.malaria import _try_malaria_special_cases
if _try_malaria_special_cases not in TABLE_REPAIR_HOOKS:
    TABLE_REPAIR_HOOKS.append(_try_malaria_special_cases)

def _safe_stem(path: Path) -> str:
    return path.resolve().stem.replace(" ", "_")


def process_markdown(
    input_path: Path,
    *,
    parser: str,
    outdir: Path,
    source_name: str | None = None,
) -> dict:
    input_path = Path(input_path).resolve()
    outdir = Path(outdir).resolve()
    source_name = source_name or _safe_stem(input_path)
    target_dir = outdir / parser / source_name
    target_dir.mkdir(parents=True, exist_ok=True)

    raw = input_path.read_text(encoding="utf-8", errors="replace")

    # 1. Decodifica cifra do PDF e Normaliza caracteres e espaços.
    decoded_raw, decoder_stats = decode_pdf_cipher(raw)
    stage_raw = PipelineStage(text=decoded_raw, stage="raw_decoded")

    # 1. Normalização base e unicode.
    stage_norm, norm_stats = normalize_text(
        stage_raw,
        collapse_inline_spaces=True,
        apply_ocr_corrections=True,
    )
    norm_stats.update(decoder_stats)

    # 2. Converte tabelas HTML → Markdown pipe-table.
    stage_tables, table_stats_obj = convert_html_tables(stage_norm)
    table_stats = asdict(table_stats_obj)

    # 3. Limpeza de OCR/ruído estrutural.
    options = CleanupOptions(
        cleanup_table_headers=True,
        cleanup_table_text_cells=True,
        preserve_pipe_count=True,
        repair_generic_technical_splits=True,
    )
    stage_ocr, ocr_stats = cleanup_ocr_text(stage_tables, options=options)

    # Limpeza final determinística
    stage_cleaned, clean_stats = clean_text(stage_ocr)
    cleaned = stage_cleaned.text

    # Rastreabilidade: registra explicitamente o delta de chars que
    # a conversão de tabelas HTML→Markdown causou, eliminando a zona
    # cinzenta entre normalize e clean na auditoria.
    table_conversion_stats = {
        "input_chars": len(stage_norm.text),
        "output_chars": len(stage_tables.text),
        "chars_delta": len(stage_tables.text) - len(stage_norm.text),
    }

    # 4. Estrutura em árvore + achata em lista de nodes.
    tree = build_tree(
        cleaned, 
        source_file=input_path.name, 
        parser=parser, 
        recognized_tables_json=table_stats.get("recognized_tables_json", [])
    )
    flat_nodes = flatten_nodes(tree)
    structure_meta = tree.get("meta", {})

    # 5. Comparação de qualidade com todos os sinais disponíveis.
    quality = compare_quality(
        raw,
        stage_norm.text,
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

    raw_file.write_text(raw, encoding="utf-8", newline="\n")
    normalized_file.write_text(stage_norm.text, encoding="utf-8", newline="\n")
    cleaned_file.write_text(cleaned, encoding="utf-8", newline="\n")
    tree_file.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    nodes_file.write_text(json.dumps(flat_nodes, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    analysis_file.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    quality_file.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    score_file.write_text(json.dumps(agg_score, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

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
        "status": "ok",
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

def _safe_process_markdown_worker(
    input_path: Path, parser: str, outdir: Path, source_name: str | None
) -> dict:
    """Worker function that catches all exceptions and returns a strict serializable dict."""
    try:
        return process_markdown(input_path, parser=parser, outdir=outdir, source_name=source_name)
    except Exception as e:
        import traceback
        return {
            "parser": parser,
            "source_name": source_name or input_path.stem,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "aggregate_score": {"total": 0.0, "grade": "F", "components": {"tables": 0.0, "noise": 0.0, "retention": 0.0}},
            "retention_chars_no_space": 0.0,
            "noise_score_raw": 0.0,
            "noise_score_cleaned": 0.0,
            "warnings": [f"ERROR: {e}"]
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
    ap.add_argument("--timeout", type=int, default=60, help="Timeout em segundos por documento (padrão: 60).")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = []

    tasks = []
    
    if args.input:
        input_path = Path(args.input).resolve()
        tasks.append((input_path, args.parser, args.source_name))
    else:
        report_path = Path(args.report).resolve()
        base = report_path.parent
        for item in _iter_from_report(report_path, args.parser):
            md_str = item["markdown_file"]
            md = Path(md_str)
            if not md.is_absolute():
                if (Path.cwd() / md_str).exists():
                    md = Path.cwd() / md_str
                elif (base / md_str).exists():
                    md = base / md_str
                else:
                    md = base.parent / md_str
            
            md = md.resolve()
            if not md.exists():
                print(f"[WARN] Markdown não encontrado: {item['markdown_file']}")
                continue
            src = Path(item.get("file", md.name)).stem.replace(" ", "_")
            tasks.append((md, item.get("parser", args.parser), src))

    max_workers = min(len(tasks), os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_doc = {
            executor.submit(_safe_process_markdown_worker, md, parser, args.outdir, src): src
            for (md, parser, src) in tasks
        }
        
        for future in concurrent.futures.as_completed(future_to_doc, timeout=args.timeout * len(tasks)):
            src = future_to_doc[future]
            try:
                # O worker já captura exceções de negócio; result() não vai subir Exception
                # a não ser que haja um crash duro do interpretador (ex. segfault).
                res = future.result()
                summary.append(res)
            except concurrent.futures.TimeoutError:
                print(f"[TIMEOUT] Processamento excedeu limite total.")
            except Exception as e:
                print(f"[CRITICAL ERROR] Worker crashed para {src}: {e}")
                summary.append({
                    "parser": "unknown",
                    "source_name": src,
                    "status": "crashed",
                    "error": str(e),
                    "aggregate_score": {"total": 0.0, "grade": "F", "components": {"tables": 0.0, "noise": 0.0, "retention": 0.0}},
                    "retention_chars_no_space": 0.0,
                    "noise_score_raw": 0.0,
                    "noise_score_cleaned": 0.0,
                    "warnings": [f"CRASH: {e}"]
                })

    # Ranking de parsers baseado nos scores agregados.
    parser_ranking = compare_parsers(summary)

    summary_out = {
        "documents": summary,
        "parser_ranking": parser_ranking,
        "recommended_parser": parser_ranking.get("winner"),
    }

    summary_file = args.outdir / "summary.json"
    summary_file.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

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
