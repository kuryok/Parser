@echo off
setlocal
cd /d "%~dp0"

REM Pós-processamento de todos os resultados MinerU do output\report.json
REM Gera: normalized.md, cleaned.md, quality.json, score.json, report.html
REM       table_conversion_stats, content_retention ajustada
python run_benchmark.py --device auto --parser docling --postprocess

pause
