@echo off
setlocal
cd /d "%~dp0"

REM Pós-processamento de um arquivo Markdown individual.
REM Edite o caminho abaixo para o seu arquivo .md.
REM Gera: normalized.md, cleaned.md, quality.json, score.json, report.html
REM       table_conversion_stats, content_retention ajustada
python -m postprocess.postprocess --input output\mineru\a_cura\a_cura\auto\a_cura.md --parser mineru --outdir output\postprocess

pause
