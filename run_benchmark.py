#!/usr/bin/env python3
"""
Laboratório para comparar MinerU vs Docling, focado em decisão de parser
primário para um pipeline RAG.

Estrutura esperada:
  docs/      -> coloque seus PDFs/imagens/documentos aqui
  output/    -> resultados serão gerados aqui

Uso básico:
  python run_benchmark.py

Rodar só MinerU:
  python run_benchmark.py --parser mineru

Rodar só Docling:
  python run_benchmark.py --parser docling

Rodar em modo rápido, limitando quantidade de arquivos:
  python run_benchmark.py --limit 2

Definir timeout por arquivo (segundos, padrão 600):
  python run_benchmark.py --timeout 300

Controle de GPU/CPU (padrão: auto-detecta CUDA e usa se disponível):
  python run_benchmark.py --device auto    (padrão)
  python run_benchmark.py --device cuda    (força GPU, falha se indisponível)
  python run_benchmark.py --device cpu     (força CPU)

Modo "híbrido" (cada parser em um device diferente): rode duas vezes,
uma por parser, cada uma com seu --device. Os resultados são acumulados
no mesmo output/report.json entre execuções (desde que não use --clean):
  python run_benchmark.py --parser mineru  --device cpu
  python run_benchmark.py --parser docling --device cuda

Por padrão:
  - processa um documento por vez
  - gera saída separada por parser/documento
  - cria report.md, report.json e report.html (comparação lado a lado)
  - aplica timeout e detecta falhas silenciosas (output vazio/curto)
  - detecta CUDA automaticamente e usa GPU se disponível, com fallback para CPU
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional


DOCS_DIR = Path("docs")
OUTPUT_DIR = Path("output")
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".docx", ".pptx", ".xlsx"}

# Abaixo desse número de caracteres, um markdown "ok" é tratado como suspeito
# (provável falha silenciosa: parser rodou mas não extraiu nada útil).
MIN_CHARS_WARNING = 50

# Linha considerada parte de uma tabela markdown se tiver >=2 pipes.
TABLE_LINE_RE = re.compile(r"^\s*\|.*\|.*\|?\s*$")


@dataclass
class ParseResult:
    parser: str
    file: str
    status: str  # "ok" | "warning" | "error" | "timeout"
    seconds: float
    output_dir: str
    markdown_file: Optional[str]
    chars: int
    lines: int
    headings: int
    table_lines: int
    images_hint: int
    formulas_hint: int
    sha256: Optional[str] = None
    error: Optional[str] = None
    warning: Optional[str] = None
    device_requested: Optional[str] = None
    device_used: Optional[str] = None
    postprocess_score: Optional[float] = None
    postprocess_grade: Optional[str] = None


@dataclass
class FileComparison:
    file: str
    sha256: str
    mineru: Optional[ParseResult] = None
    docling: Optional[ParseResult] = None
    similarity_ratio: Optional[float] = None  # difflib ratio entre os dois markdowns


# ---------------------------------------------------------------------------
# Detecção de device (CUDA/CPU)
# ---------------------------------------------------------------------------

def detect_cuda() -> tuple[bool, str]:
    """
    Verifica se o PyTorch instalado vê uma GPU CUDA.
    Retorna (disponivel, descricao). Não levanta exceção se torch não
    estiver instalado ou se a GPU não tiver kernels compatíveis.
    """
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return False, "torch instalado, mas torch.cuda.is_available() == False (CPU)"

        try:
            name = torch.cuda.get_device_name(0)
        except Exception as exc:
            return False, f"torch.cuda.is_available() == True, mas falhou ao consultar GPU: {exc}"

        # Checagem extra: tenta uma operação mínima na GPU para detectar
        # caso clássico de "sm_XXX não suportado pelo binário do torch"
        # (comum em GPUs novas com builds estáveis antigas).
        try:
            _ = torch.zeros(1, device="cuda") + 1
        except Exception as exc:
            return False, (
                f"GPU detectada ({name}), mas operação CUDA falhou "
                f"(provável incompatibilidade de arquitetura/build do torch): {exc}"
            )

        cuda_ver = getattr(torch.version, "cuda", "desconhecida")
        return True, f"GPU: {name} | CUDA (torch): {cuda_ver} | torch: {torch.__version__}"

    except ImportError:
        return False, "torch não está instalado neste ambiente"


def resolve_device(requested: str) -> tuple[str, str]:
    """
    Resolve o device efetivo a partir de --device (auto/cuda/cpu).
    Retorna (device_efetivo, mensagem_log).
    Levanta SystemExit se --device cuda for pedido mas CUDA não disponível.
    """
    available, info = detect_cuda()

    if requested == "cpu":
        return "cpu", f"Device forçado para CPU. ({info})"

    if requested == "cuda":
        if not available:
            raise SystemExit(
                f"--device cuda foi solicitado, mas CUDA não está disponível.\n"
                f"Detalhe: {info}\n"
                f"Use --device cpu ou --device auto, ou corrija a instalação do torch/CUDA."
            )
        return "cuda", f"Device forçado para CUDA. ({info})"

    # auto
    if available:
        return "cuda", f"Device auto-detectado: CUDA. ({info})"
    return "cpu", f"Device auto-detectado: CPU (fallback). ({info})"


def ensure_dirs() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def list_input_files(limit: Optional[int] = None) -> list[Path]:
    files = [
        p for p in sorted(DOCS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if limit:
        files = files[:limit]
    return files


def safe_name(path: Path) -> str:
    return path.stem.replace(" ", "_").replace(".", "_")


def read_text_safe(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def markdown_stats(md_path: Optional[Path]) -> dict:
    if not md_path or not md_path.exists():
        return {
            "chars": 0,
            "lines": 0,
            "headings": 0,
            "table_lines": 0,
            "images_hint": 0,
            "formulas_hint": 0,
        }

    text = read_text_safe(md_path)
    lines = text.splitlines()

    return {
        "chars": len(text),
        "lines": len(lines),
        "headings": sum(1 for line in lines if line.lstrip().startswith("#")),
        "table_lines": sum(1 for line in lines if TABLE_LINE_RE.match(line)),
        "images_hint": text.count("![") + text.lower().count("<img"),
        "formulas_hint": text.count("$$") + text.count("\\[") + text.count("\\("),
    }


def find_first_markdown(folder: Path) -> Optional[Path]:
    candidates = sorted(folder.rglob("*.md"))
    if not candidates:
        return None
    return candidates[0]


def run_command(cmd: list[str], cwd: Optional[Path] = None, timeout: Optional[int] = None):
    """Executa comando com timeout. Retorna (returncode, stdout, stderr, timed_out)."""
    return run_command_env(cmd, env=None, cwd=cwd, timeout=timeout)


def run_command_env(
    cmd: list[str],
    env: Optional[dict],
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
):
    """Como run_command, mas permite passar um dict de environment customizado."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="ignore")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="ignore")
        return None, stdout, stderr, True


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def run_mineru(input_file: Path, backend: str, timeout: Optional[int], device: str) -> ParseResult:
    parser_name = "mineru"
    out_dir = OUTPUT_DIR / parser_name / safe_name(input_file)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    cmd = [
        "mineru",
        "-p", str(input_file),
        "-o", str(out_dir),
        "-b", backend,
        "-d", device,
    ]

    # MinerU também lê a env var MINERU_DEVICE_MODE em algumas versões;
    # setamos as duas formas para cobrir versões diferentes do CLI.
    import os
    env = os.environ.copy()
    env["MINERU_DEVICE_MODE"] = device

    proc_returncode, stdout, stderr, timed_out = run_command_env(cmd, env=env, timeout=timeout)
    seconds = time.perf_counter() - start

    log_file = out_dir / "mineru_command.log"
    log_file.write_text(
        "COMMAND:\n"
        + " ".join(cmd)
        + f"\n\nMINERU_DEVICE_MODE={device}\n"
        + "\n\nSTDOUT:\n"
        + stdout
        + "\n\nSTDERR:\n"
        + stderr,
        encoding="utf-8",
    )

    md_path = find_first_markdown(out_dir)
    stats = markdown_stats(md_path)

    if timed_out:
        return ParseResult(
            parser=parser_name,
            file=str(input_file),
            status="timeout",
            seconds=seconds,
            output_dir=str(out_dir),
            markdown_file=str(md_path) if md_path else None,
            error=f"MinerU excedeu o timeout de {timeout}s. Veja {log_file}",
            device_requested=device,
            device_used=device,
            **stats,
        )

    if proc_returncode != 0:
        return ParseResult(
            parser=parser_name,
            file=str(input_file),
            status="error",
            seconds=seconds,
            output_dir=str(out_dir),
            markdown_file=str(md_path) if md_path else None,
            error=f"MinerU retornou código {proc_returncode}. Veja {log_file}",
            device_requested=device,
            device_used=device,
            **stats,
        )

    warning = None
    if stats["chars"] < MIN_CHARS_WARNING:
        warning = (
            f"Markdown gerado com apenas {stats['chars']} caracteres "
            f"(possível falha silenciosa de extração)."
        )

    return ParseResult(
        parser=parser_name,
        file=str(input_file),
        status="warning" if warning else "ok",
        seconds=seconds,
        output_dir=str(out_dir),
        markdown_file=str(md_path) if md_path else None,
        error=None,
        warning=warning,
        device_requested=device,
        device_used=device,
        **stats,
    )


def run_docling(input_file: Path, timeout: Optional[int], device: str) -> ParseResult:
    """
    Docling roda em subprocesso isolado (worker '--_docling-worker'), o que
    nos dá timeout real mesmo se o Docling travar. O device (cuda/cpu) é
    passado ao worker e configurado via AcceleratorOptions do Docling.
    """
    parser_name = "docling"
    out_dir = OUTPUT_DIR / parser_name / safe_name(input_file)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_docling-worker",
        "--_docling-input", str(input_file),
        "--_docling-outdir", str(out_dir),
        "--_docling-device", device,
    ]

    returncode, stdout, stderr, timed_out = run_command(cmd, timeout=timeout)
    seconds = time.perf_counter() - start

    log_file = out_dir / "docling_command.log"
    log_file.write_text(
        "COMMAND:\n" + " ".join(cmd) + "\n\nSTDOUT:\n" + stdout + "\n\nSTDERR:\n" + stderr,
        encoding="utf-8",
    )

    md_path = out_dir / f"{safe_name(input_file)}.md"
    md_path = md_path if md_path.exists() else find_first_markdown(out_dir)
    stats = markdown_stats(md_path)

    if timed_out:
        return ParseResult(
            parser=parser_name,
            file=str(input_file),
            status="timeout",
            seconds=seconds,
            output_dir=str(out_dir),
            markdown_file=str(md_path) if md_path else None,
            error=f"Docling excedeu o timeout de {timeout}s. Veja {log_file}",
            device_requested=device,
            device_used=device,
            **stats,
        )

    if returncode != 0:
        return ParseResult(
            parser=parser_name,
            file=str(input_file),
            status="error",
            seconds=seconds,
            output_dir=str(out_dir),
            markdown_file=str(md_path) if md_path else None,
            error=f"Docling retornou código {returncode}. Veja {log_file}",
            device_requested=device,
            device_used=device,
            **stats,
        )

    warning = None
    if stats["chars"] < MIN_CHARS_WARNING:
        warning = (
            f"Markdown gerado com apenas {stats['chars']} caracteres "
            f"(possível falha silenciosa de extração)."
        )

    return ParseResult(
        parser=parser_name,
        file=str(input_file),
        status="warning" if warning else "ok",
        seconds=seconds,
        output_dir=str(out_dir),
        markdown_file=str(md_path) if md_path else None,
        error=None,
        warning=warning,
        device_requested=device,
        device_used=device,
        **stats,
    )


def _docling_worker(input_file: Path, out_dir: Path, device: str) -> int:
    """Processo filho isolado: roda o Docling e grava markdown/json. Retorna exit code."""
    converter = None
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import (
            AcceleratorDevice,
            AcceleratorOptions,
            PdfPipelineOptions,
        )
        from docling.datamodel.base_models import InputFormat

        accel_device = AcceleratorDevice.CUDA if device == "cuda" else AcceleratorDevice.CPU

        pipeline_options = PdfPipelineOptions()
        pipeline_options.accelerator_options = AcceleratorOptions(device=accel_device)

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
    except ImportError as exc:
        # Versão do Docling sem suporte a AcceleratorOptions: cai para o
        # DocumentConverter padrão (o Docling decide o device internamente).
        (out_dir / "docling_accelerator_warning.log").write_text(
            f"AcceleratorOptions indisponível nesta versão do Docling, "
            f"usando DocumentConverter padrão (device='{device}' ignorado): {exc}",
            encoding="utf-8",
        )
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()

    try:
        result = converter.convert(str(input_file))
        doc = result.document

        md = doc.export_to_markdown()
        md_path = out_dir / f"{safe_name(input_file)}.md"
        md_path.write_text(md, encoding="utf-8")

        try:
            json_path = out_dir / f"{safe_name(input_file)}.json"
            json_data = doc.export_to_dict()
            json_path.write_text(
                json.dumps(json_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            (out_dir / "docling_json_warning.log").write_text(str(exc), encoding="utf-8")

        return 0
    except Exception as exc:
        (out_dir / "docling_error.log").write_text(repr(exc), encoding="utf-8")
        return 1


# ---------------------------------------------------------------------------
# Comparação e relatórios
# ---------------------------------------------------------------------------

def compute_similarity(mineru_md: Optional[Path], docling_md: Optional[Path]) -> Optional[float]:
    if not mineru_md or not docling_md:
        return None
    if not mineru_md.exists() or not docling_md.exists():
        return None

    a = read_text_safe(mineru_md)
    b = read_text_safe(docling_md)

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).quick_ratio()


def build_comparisons(files: list[Path], results: list[ParseResult]) -> list[FileComparison]:
    by_file: dict[str, FileComparison] = {}

    for f in files:
        by_file[str(f)] = FileComparison(file=str(f), sha256=file_sha256(f))

    for r in results:
        comp = by_file.setdefault(r.file, FileComparison(file=r.file, sha256=""))
        if r.parser == "mineru":
            comp.mineru = r
        elif r.parser == "docling":
            comp.docling = r

    for comp in by_file.values():
        mineru_md = Path(comp.mineru.markdown_file) if comp.mineru and comp.mineru.markdown_file else None
        docling_md = Path(comp.docling.markdown_file) if comp.docling and comp.docling.markdown_file else None
        comp.similarity_ratio = compute_similarity(mineru_md, docling_md)

    return list(by_file.values())


def write_report_md(results: list[ParseResult], comparisons: list[FileComparison]) -> None:
    report_path = OUTPUT_DIR / "report.md"

    lines = []
    lines.append("# Relatório de comparação: MinerU vs Docling\n")
    lines.append("## Resumo por execução\n")
    lines.append(
        "| Parser | Device | Arquivo | Status | Tempo | Chars | Linhas | Títulos | "
        "Linhas de tabela | Imagens hint | Fórmulas hint | PP Score | PP Grade | Aviso/Erro |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")

    for r in results:
        note = r.error or r.warning or ""
        device_label = r.device_used or "-"
        pp_score = f"{r.postprocess_score:.1f}" if r.postprocess_score is not None else "-"
        pp_grade = r.postprocess_grade or "-"
        lines.append(
            f"| {r.parser} | {device_label} | {Path(r.file).name} | {r.status} | "
            f"{r.seconds:.2f}s | {r.chars} | {r.lines} | {r.headings} | "
            f"{r.table_lines} | {r.images_hint} | {r.formulas_hint} | "
            f"{pp_score} | {pp_grade} | {note} |"
        )

    lines.append("\n## Similaridade textual entre saídas (MinerU vs Docling)\n")
    lines.append("Ratio do `difflib.SequenceMatcher` (0 = totalmente diferente, 1 = idêntico).")
    lines.append("Útil para priorizar quais documentos revisar manualmente primeiro.\n")
    lines.append("| Arquivo | Similaridade | SHA256 (entrada) |")
    lines.append("|---|---:|---|")
    for comp in comparisons:
        sim = "-" if comp.similarity_ratio is None else f"{comp.similarity_ratio:.3f}"
        lines.append(f"| {Path(comp.file).name} | {sim} | `{comp.sha256[:12]}...` |")

    lines.append("\n## Onde olhar\n")
    lines.append("- MinerU: `output/mineru/NOME_DO_DOCUMENTO/`")
    lines.append("- Docling: `output/docling/NOME_DO_DOCUMENTO/`")
    lines.append("- Comparação lado a lado: `output/report.html`")
    lines.append("- Dados completos: `output/report.json`")

    lines.append("\n## Critérios manuais de validação (priorize arquivos com baixa similaridade)\n")
    lines.append("1. A ordem de leitura ficou correta?")
    lines.append("2. Títulos e subtítulos foram preservados?")
    lines.append("3. Tabelas ficaram legíveis e estruturadas?")
    lines.append("4. Imagens foram referenciadas corretamente?")
    lines.append("5. Fórmulas viraram LaTeX corretamente?")
    lines.append("6. PDF escaneado teve OCR aceitável?")
    lines.append("7. Cabeçalhos, rodapés e números de página poluíram o texto?")
    lines.append("8. O Markdown ficou bom para chunking em RAG (blocos coerentes, sem quebras estranhas)?")

    lines.append("\n## Critérios automatizados que já entram nesta decisão\n")
    lines.append("- **status=error/timeout**: desclassifica o parser para aquele documento (penalidade forte).")
    lines.append("- **status=warning** (output muito curto): indica possível falha silenciosa, mesmo com exit code 0.")
    lines.append("- **table_lines**: proxy melhor de extração de tabelas do que contar `|` cru.")
    lines.append("- **similaridade baixa**: sinaliza divergência grande, exige revisão manual prioritária.")

    problems = [r for r in results if r.status in ("error", "timeout")]
    warnings = [r for r in results if r.status == "warning"]

    if problems:
        lines.append("\n## Erros / Timeouts\n")
        for r in problems:
            lines.append(f"- `{r.parser}` em `{Path(r.file).name}` ({r.status}): {r.error}")

    if warnings:
        lines.append("\n## Avisos (possível falha silenciosa)\n")
        for r in warnings:
            lines.append(f"- `{r.parser}` em `{Path(r.file).name}`: {r.warning}")

    lines.append("\n## Recomendação automática (heurística simples)\n")
    lines.append(_recommend_text(results))

    report_path.write_text("\n".join(lines), encoding="utf-8")


def _recommend_text(results: list[ParseResult]) -> str:
    """Heurística de ranking — usa postprocess_score quando disponível,
    senão fallback para heurística simples de status/estrutura."""
    score = {"mineru": 0, "docling": 0}

    by_file: dict[str, dict[str, ParseResult]] = {}
    for r in results:
        by_file.setdefault(r.file, {})[r.parser] = r

    has_postprocess = False
    pp_scores: dict[str, list[float]] = {"mineru": [], "docling": []}

    for file, parsers in by_file.items():
        m = parsers.get("mineru")
        d = parsers.get("docling")
        if not m or not d:
            continue

        # Se ambos têm postprocess_score, usa diretamente.
        if m.postprocess_score is not None and d.postprocess_score is not None:
            has_postprocess = True
            pp_scores["mineru"].append(m.postprocess_score)
            pp_scores["docling"].append(d.postprocess_score)
            if m.postprocess_score > d.postprocess_score:
                score["mineru"] += 1
            elif d.postprocess_score > m.postprocess_score:
                score["docling"] += 1
            continue

        # Fallback: heurística simplificada.
        for name, r in (("mineru", m), ("docling", d)):
            if r.status in ("error", "timeout"):
                score[name] -= 2
            elif r.status == "warning":
                score[name] -= 1
            else:
                score[name] += 1

        # parser com mais sinais estruturais (headings + table_lines) ganha ponto,
        # desde que não esteja em erro/warning
        if m.status == "ok" and d.status == "ok":
            m_struct = m.headings + m.table_lines
            d_struct = d.headings + d.table_lines
            if m_struct > d_struct:
                score["mineru"] += 1
            elif d_struct > m_struct:
                score["docling"] += 1

    lines = []
    if has_postprocess:
        # Médias dos scores de postprocess.
        for name in ("mineru", "docling"):
            if pp_scores[name]:
                avg = sum(pp_scores[name]) / len(pp_scores[name])
                lines.append(
                    f"- Score postprocess médio — {name}: {avg:.1f}/100 "
                    f"({len(pp_scores[name])} doc(s))"
                )
        lines.append(f"- Comparação doc-a-doc — MinerU: {score['mineru']}, Docling: {score['docling']}")
    else:
        lines.append(f"- Pontuação heurística — MinerU: {score['mineru']}, Docling: {score['docling']}")

    if score["mineru"] > score["docling"]:
        lines.append("- Tendência: **MinerU** teve melhor desempenho geral nesta amostra.")
    elif score["docling"] > score["mineru"]:
        lines.append("- Tendência: **Docling** teve melhor desempenho geral nesta amostra.")
    else:
        lines.append("- Tendência: **empate** — decida com base na revisão manual dos `.md`.")

    method = "scores de postprocess" if has_postprocess else "heurística simples"
    lines.append(
        f"- Esta pontuação usa {method}. "
        f"A decisão final deve vir da revisão manual "
        f"guiada pelo `report.html`, priorizando arquivos com baixa similaridade."
    )
    return "\n".join(lines)


def write_report_json(results: list[ParseResult], comparisons: list[FileComparison]) -> None:
    json_path = OUTPUT_DIR / "report.json"
    payload = {
        "results": [asdict(r) for r in results],
        "comparisons": [
            {
                "file": c.file,
                "sha256": c.sha256,
                "similarity_ratio": c.similarity_ratio,
                "mineru": asdict(c.mineru) if c.mineru else None,
                "docling": asdict(c.docling) if c.docling else None,
            }
            for c in comparisons
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_report_html(comparisons: list[FileComparison]) -> None:
    """Gera HTML simples com markdown bruto (escapado) lado a lado, por documento."""
    html_path = OUTPUT_DIR / "report.html"

    sections = []
    for comp in comparisons:
        name = html.escape(Path(comp.file).name)
        sim = "-" if comp.similarity_ratio is None else f"{comp.similarity_ratio:.3f}"

        def block(result: Optional[ParseResult], label: str) -> str:
            if not result:
                return f"<div class='col'><h3>{label}</h3><p class='missing'>Sem resultado</p></div>"

            status_class = result.status
            meta = (
                f"status: <b>{html.escape(result.status)}</b> | "
                f"device: {html.escape(result.device_used or '-')} | "
                f"tempo: {result.seconds:.2f}s | chars: {result.chars} | "
                f"linhas: {result.lines} | headings: {result.headings} | "
                f"table_lines: {result.table_lines} | imgs: {result.images_hint} | "
                f"formulas: {result.formulas_hint}"
            )
            note = ""
            if result.error:
                note = f"<p class='error'>{html.escape(result.error)}</p>"
            elif result.warning:
                note = f"<p class='warning'>{html.escape(result.warning)}</p>"

            content = ""
            if result.markdown_file and Path(result.markdown_file).exists():
                raw = read_text_safe(Path(result.markdown_file))
                content = f"<pre class='md'>{html.escape(raw)}</pre>"
            else:
                content = "<p class='missing'>Markdown não encontrado.</p>"

            return (
                f"<div class='col {status_class}'>"
                f"<h3>{label}</h3>"
                f"<p class='meta'>{meta}</p>"
                f"{note}"
                f"{content}"
                f"</div>"
            )

        sections.append(
            f"<section>"
            f"<h2>{name} <span class='sim'>similaridade: {sim}</span></h2>"
            f"<div class='row'>"
            f"{block(comp.mineru, 'MinerU')}"
            f"{block(comp.docling, 'Docling')}"
            f"</div>"
            f"</section>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Comparação MinerU vs Docling</title>
<style>
  body {{ font-family: -apple-system, Arial, sans-serif; margin: 1.5rem; color: #222; }}
  h1 {{ margin-bottom: 0.2rem; }}
  section {{ margin-bottom: 2.5rem; border-top: 2px solid #ddd; padding-top: 1rem; }}
  h2 {{ font-size: 1.1rem; }}
  .sim {{ font-size: 0.85rem; color: #555; font-weight: normal; }}
  .row {{ display: flex; gap: 1rem; }}
  .col {{ flex: 1; min-width: 0; border: 1px solid #ddd; border-radius: 6px; padding: 0.75rem; background: #fafafa; }}
  .col.error, .col.timeout {{ background: #fff0f0; border-color: #e0a0a0; }}
  .col.warning {{ background: #fffaf0; border-color: #e0c080; }}
  .meta {{ font-size: 0.8rem; color: #555; margin: 0.25rem 0 0.5rem; }}
  .error {{ color: #b00020; font-weight: bold; }}
  .warning {{ color: #a05a00; font-weight: bold; }}
  .missing {{ color: #999; font-style: italic; }}
  pre.md {{ white-space: pre-wrap; word-break: break-word; max-height: 500px; overflow: auto;
            background: #fff; border: 1px solid #eee; padding: 0.5rem; font-size: 0.8rem; }}
</style>
</head>
<body>
<h1>Comparação MinerU vs Docling</h1>
<p>Use este relatório para revisão manual lado a lado. Priorize documentos com
baixa similaridade e status diferente de "ok".</p>
{''.join(sections)}
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")


def _parsers_to_run(parser_arg: str) -> set[str]:
    if parser_arg == "both":
        return {"mineru", "docling"}
    return {parser_arg}


def _load_previous_results() -> list[ParseResult]:
    """Carrega resultados de output/report.json de uma execução anterior, se existir."""
    json_path = OUTPUT_DIR / "report.json"
    if not json_path.exists():
        return []

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        raw_results = payload.get("results", [])
        results = []
        for r in raw_results:
            # Remove chaves que não existem mais no dataclass (forward-compat)
            valid_keys = {f.name for f in ParseResult.__dataclass_fields__.values()}
            filtered = {k: v for k, v in r.items() if k in valid_keys}
            results.append(ParseResult(**filtered))
        return results
    except Exception:
        # Se o report.json estiver corrompido/formato antigo, ignora silenciosamente.
        return []


def _run_postprocess(result: ParseResult, process_markdown_fn, outdir: Path) -> ParseResult:
    """Roda o postprocess para um ParseResult com status 'ok' e anexa o score."""
    try:
        md_path = Path(result.markdown_file)
        if not md_path.exists():
            print(f"   [postprocess] Markdown não encontrado: {md_path}")
            return result

        summary = process_markdown_fn(
            md_path,
            parser=result.parser,
            outdir=outdir,
        )
        agg = summary.get("aggregate_score", {})
        result.postprocess_score = agg.get("total")
        result.postprocess_grade = agg.get("grade")
        grade = agg.get("grade", "?")
        total = agg.get("total", 0)
        print(f"   [postprocess] Score: {total}/100 (grade {grade})")
    except Exception as exc:
        print(f"   [postprocess] Erro ao rodar postprocess: {exc}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parser",
        choices=["both", "mineru", "docling"],
        default="both",
        help="Qual parser rodar.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade de documentos processados.",
    )
    parser.add_argument(
        "--mineru-backend",
        default="pipeline",
        help="Backend do MinerU. Comece com pipeline.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout em segundos por (arquivo, parser). Padrão 600.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help=(
            "Device para os parsers. 'auto' detecta CUDA e usa se disponível, "
            "com fallback para CPU. 'cuda' força GPU (falha se indisponível). "
            "'cpu' força CPU."
        ),
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Apaga a pasta output antes de rodar.",
    )
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help=(
            "Roda o pipeline de pós-processamento (normalização, conversão de "
            "tabelas, limpeza, scoring) automaticamente para cada resultado 'ok'. "
            "Os scores do postprocess são usados no ranking final."
        ),
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Salva os resultados desta execução como baseline de regressão em output/baseline.json.",
    )

    # Flags internas para o worker isolado do Docling (não use diretamente).
    parser.add_argument("--_docling-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_docling-input", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_docling-outdir", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--_docling-device", type=str, default="cpu", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args._docling_worker:
        return _docling_worker(
            Path(args._docling_input), Path(args._docling_outdir), args._docling_device
        )

    ensure_dirs()

    if args.clean and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        OUTPUT_DIR.mkdir(exist_ok=True)

    device, device_msg = resolve_device(args.device)
    print(f"[device] {device_msg}")
    print(f"[device] Usando device='{device}' para esta execução.")

    files = list_input_files(limit=args.limit)

    if not files:
        print("Nenhum arquivo encontrado.")
        print("Coloque PDFs/imagens/DOCX/PPTX/XLSX na pasta docs/ e rode novamente.")
        return 1

    # Carrega resultados de execuções anteriores (modo híbrido: cada parser
    # rodado separadamente, ex: mineru em CPU e docling em CUDA) e substitui
    # entradas (parser, file) que estão sendo refeitas nesta execução.
    results: list[ParseResult] = _load_previous_results()
    results = [
        r for r in results
        if not (r.parser in _parsers_to_run(args.parser) and any(r.file == str(f) for f in files))
    ]

    # Import condicional do postprocess (só quando --postprocess está ativo).
    _process_markdown = None
    if args.postprocess:
        try:
            from postprocess.postprocess import process_markdown as _process_markdown
            print("[postprocess] Pipeline de pós-processamento habilitado.")
        except ImportError as exc:
            print(f"[postprocess] AVISO: não foi possível importar postprocess: {exc}")
            print("[postprocess] Continuando sem pós-processamento.")

    postprocess_outdir = OUTPUT_DIR / "postprocess"
    
    # Carrega baseline se existir
    baseline: dict[tuple[str, str], float] = {}
    baseline_path = OUTPUT_DIR / "baseline.json"
    if baseline_path.exists():
        try:
            baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
            for r in baseline_data.get("results", []):
                if r.get("postprocess_score") is not None:
                    baseline[(r["parser"], r["file"])] = float(r["postprocess_score"])
        except Exception:
            pass

    print(f"Arquivos encontrados: {len(files)}")
    for input_file in files:
        print(f"\n=== Processando: {input_file.name} ===")

        if args.parser in {"both", "mineru"}:
            print(f"-> MinerU (device={device})...")
            result = run_mineru(input_file, backend=args.mineru_backend, timeout=args.timeout, device=device)
            results.append(result)
            print(f"   {result.status} em {result.seconds:.2f}s")
            if _process_markdown and result.status == "ok" and result.markdown_file:
                result = _run_postprocess(result, _process_markdown, postprocess_outdir)
                if result.postprocess_score is not None:
                    base_score = baseline.get((result.parser, input_file.name))
                    if base_score is not None:
                        diff = result.postprocess_score - base_score
                        if diff < -5.0:
                            print(f"   ⚠️ [ALERTA DE REGRESSÃO] Score caiu {abs(diff):.1f} pontos! (Baseline: {base_score:.1f} -> Atual: {result.postprocess_score:.1f})")

        if args.parser in {"both", "docling"}:
            print(f"-> Docling (device={device})...")
            result = run_docling(input_file, timeout=args.timeout, device=device)
            results.append(result)
            print(f"   {result.status} em {result.seconds:.2f}s")
            if _process_markdown and result.status == "ok" and result.markdown_file:
                result = _run_postprocess(result, _process_markdown, postprocess_outdir)
                if result.postprocess_score is not None:
                    base_score = baseline.get((result.parser, input_file.name))
                    if base_score is not None:
                        diff = result.postprocess_score - base_score
                        if diff < -5.0:
                            print(f"   ⚠️ [ALERTA DE REGRESSÃO] Score caiu {abs(diff):.1f} pontos! (Baseline: {base_score:.1f} -> Atual: {result.postprocess_score:.1f})")

    comparisons = build_comparisons(files, results)

    write_report_json(results, comparisons)
    write_report_md(results, comparisons)
    write_report_html(comparisons)

    print("\nFinalizado.")
    print("Veja o relatório em: output/report.md")
    print("Veja a comparação lado a lado em: output/report.html")
    print("Veja o JSON em: output/report.json")
    if args.postprocess:
        print("Veja os resultados do postprocess em: output/postprocess/")

    if args.save_baseline:
        shutil.copy2(OUTPUT_DIR / "report.json", baseline_path)
        print(f"\n[baseline] Baseline de regressão salvo com sucesso em: {baseline_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
