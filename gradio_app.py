from __future__ import annotations

import html
import shutil
import subprocess
import uuid
from pathlib import Path

import gradio as gr


BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
OUTPUT_DIR = BASE_DIR / "output"
POSTPROCESS_DIR = OUTPUT_DIR / "postprocess"

DOCS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def safe_filename(name: str) -> str:
    name = Path(name).name
    return "".join(c if c.isalnum() or c in "._- " else "_" for c in name).strip()


def run_cmd(cmd: list[str], timeout: int = 3600) -> tuple[int, str, str]:
    result = subprocess.run(
        cmd,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
    )
    return result.returncode, result.stdout, result.stderr


def find_output_files(parser: str) -> list[str]:
    files = []

    for name in ["report.html", "report.json", "report.md"]:
        p = OUTPUT_DIR / name
        if p.exists():
            files.append(str(p))

    post_dir = POSTPROCESS_DIR / parser
    if post_dir.exists():
        for ext in ["*.html", "*.json", "*.md"]:
            files.extend(str(p) for p in sorted(post_dir.rglob(ext))[-20:])

    return files


def run_pipeline(file, parser: str, device: str, postprocess: bool, clean: bool, timeout: int):
    if file is None:
        return "Envie um arquivo primeiro.", [], "<div style='color: red; padding: 20px;'>Erro: Nenhum arquivo enviado.</div>"

    job_id = uuid.uuid4().hex[:10]
    src_path = Path(file.name)
    dst_path = DOCS_DIR / f"{job_id}_{safe_filename(src_path.name)}"
    shutil.copy(src_path, dst_path)

    cmd = [
        "python",
        "run_benchmark.py",
        "--parser",
        parser,
        "--device",
        device,
    ]

    if clean:
        cmd.append("--clean")

    cmd.extend(["--limit", "1"])

    try:
        code, stdout, stderr = run_cmd(cmd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT após {timeout}s\nComando: {' '.join(cmd)}", [], "<div style='padding: 20px;'>Timeout na extração.</div>"

    post_log = ""
    if postprocess:
        report_json = OUTPUT_DIR / "report.json"
        if report_json.exists():
            post_cmd = [
                "python",
                "-m",
                "postprocess.postprocess",
                "--report",
                str(report_json),
                "--parser",
                parser,
                "--outdir",
                str(POSTPROCESS_DIR),
            ]
            try:
                p_code, p_stdout, p_stderr = run_cmd(post_cmd, timeout=timeout)
                post_log = f"""

POSTPROCESS
Comando: {' '.join(post_cmd)}
Returncode: {p_code}

STDOUT:
{p_stdout[-4000:]}

STDERR:
{p_stderr[-4000:]}
"""
            except subprocess.TimeoutExpired:
                post_log = f"\n\nPOSTPROCESS TIMEOUT após {timeout}s"
        else:
            post_log = "\n\nPOSTPROCESS não executado: output/report.json não encontrado."

    log = f"""JOB: {job_id}
Arquivo enviado: {dst_path}

BENCHMARK
Comando: {' '.join(cmd)}
Returncode: {code}

STDOUT:
{stdout[-5000:]}

STDERR:
{stderr[-5000:]}
{post_log}
"""

    files = find_output_files(parser)
    
    # Extração do HTML do relatório de pós-processamento para exibição
    html_viewer_content = "<div style='text-align: center; color: #888; padding: 50px;'>Nenhum relatório de pós-processamento encontrado.</div>"
    if postprocess:
        post_dir = POSTPROCESS_DIR / parser
        if post_dir.exists():
            # Busca o report.html gerado mais recentemente no diretório de postprocess
            reports = list(post_dir.rglob("report.html"))
            if reports:
                latest_report = max(reports, key=lambda p: p.stat().st_mtime)
                content = latest_report.read_text(encoding="utf-8")
                # Embutir em um iframe para evitar vazamento de CSS (body margin, fonts, etc) na interface do Gradio
                escaped_content = html.escape(content)
                html_viewer_content = f"""<iframe srcdoc="{escaped_content}" style="width: 100%; height: 75vh; border: 1px solid #e5e7eb; border-radius: 8px; background-color: white;"></iframe>"""

    return log, files, html_viewer_content


with gr.Blocks(title="MinerU / Docling Pipeline") as demo:
    gr.Markdown("# MinerU / Docling Pipeline")
    gr.Markdown("Interface para extração, benchmark e pós-processamento de documentos.")

    with gr.Row():
        # Sidebar (Lado Esquerdo)
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### ⚙️ Configurações & Ingestão")
            file_input = gr.File(label="Arquivo de entrada")
            
            gr.Markdown("#### Opções do Parser")
            parser = gr.Radio(["mineru", "docling"], value="mineru", label="Parser")
            device = gr.Radio(["auto", "cuda", "cpu"], value="auto", label="Device")
            postprocess = gr.Checkbox(value=True, label="Rodar Postprocess automático")
            
            gr.Markdown("#### Avançado")
            clean = gr.Checkbox(value=False, label="Limpar output/ antes de rodar (--clean)")
            timeout = gr.Number(value=3600, precision=0, label="Timeout em segundos")
            
            run_btn = gr.Button("▶ Rodar Pipeline", variant="primary", size="lg")

        # Área Principal (Centro/Direita)
        with gr.Column(scale=3):
            gr.Markdown("### 👁️ Visualização do Relatório (Raw vs Clean)")
            html_output = gr.HTML(
                value="<div style='text-align: center; color: #888; border: 1px dashed #ccc; border-radius: 8px; padding: 100px;'>O relatório comparativo HTML do pós-processamento será exibido aqui.</div>",
                label="Visualizador HTML"
            )

    gr.Markdown("---")

    # Seção Inferior
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Downloads")
            files_output = gr.File(label="Arquivos gerados", file_count="multiple")
        
        with gr.Column(scale=2):
            gr.Markdown("### 📋 Log de Execução")
            # Correção: Removido o argumento show_copy_button
            log_output = gr.Textbox(label="Log", lines=12, max_lines=25)

    run_btn.click(
        run_pipeline,
        inputs=[file_input, parser, device, postprocess, clean, timeout],
        outputs=[log_output, files_output, html_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())