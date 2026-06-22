# Parser Benchmark — MinerU vs Docling para RAG

Laboratório de decisão de parser primário para pipelines **RAG** (Retrieval-Augmented Generation).

Compara **MinerU** e **Docling** na extração de PDFs e documentos, com pipeline completo de pós-processamento determinístico para produzir Markdown de qualidade para ingestão vetorial.

---

## Estrutura do Projeto

```
Parser/
├── docs/                        # Coloque seus PDFs aqui (ignorado pelo git)
├── output/                      # Saídas geradas (ignorado pelo git)
├── postprocess/                 # Pipeline de pós-processamento
│   ├── postprocess.py           # Orquestrador principal
│   ├── normalize.py             # Normalização de caracteres e espaços
│   ├── domain_patches/          # Heurísticas de correção isoladas por domínio
│   │   └── malaria.py           # Patches para extração do documento doencas.pdf
│   ├── table_recognize.py       # Conversão HTML → Markdown pipe-table
│   ├── ocr_cleanup.py           # Limpeza de ruído OCR
│   ├── clean.py                 # Remoção de lixo (rodapés, números de página)
│   ├── structure.py             # Árvore hierárquica de nós (RAG-ready)
│   ├── quality.py               # Métricas de qualidade table-aware
│   ├── scoring.py               # Score agregado 0–100 (grade A–F)
│   ├── report.py                # Relatório HTML por documento
│   └── analyzer.py              # Análise estatística do texto
├── tests/                       # Testes de contrato do pipeline
├── run_benchmark.py             # Script principal de benchmark
├── gradio_app.py                # Interface visual (Gradio)
├── requirements.txt             # Dependências Python
└── ativar_venv.bat              # Ativação do ambiente virtual (Windows)
```

---

## Instalação

```bash
# Windows
ativar_venv.bat

# Linux/Mac
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Uso Rápido

### Rodar benchmark completo (ambos os parsers)

```bash
python run_benchmark.py
```

### Rodar apenas um parser

```bash
python run_benchmark.py --parser mineru
python run_benchmark.py --parser docling
```

### Com pós-processamento automático

```bash
python run_benchmark.py --postprocess
```

### Controle de hardware

```bash
python run_benchmark.py --device cuda   # Força GPU
python run_benchmark.py --device cpu    # Força CPU
python run_benchmark.py --device auto   # Detecta automaticamente (padrão)
```

### Scripts auxiliares (Windows)

| Script | Descrição |
|---|---|
| `run_benchmark-postprocess_mineru.bat` | Benchmark + postprocess MinerU |
| `run_benchmark-postprocess_docling.bat` | Benchmark + postprocess Docling |
| `run_postprocess_mineru.bat` | Pós-processa saídas MinerU existentes |
| `run_postprocess_docling.bat` | Pós-processa saídas Docling existentes |
| `run_postprocess_one_file.bat` | Pós-processa um arquivo `.md` específico |

---

## Pipeline de Pós-processamento

```
Raw Markdown
    │
    ▼
normalize_text()          # Unicode NFKC, entidades HTML, espaços invisíveis
    │
    ▼
convert_html_tables()     # HTML <table> → Markdown pipe-table
    │                     # rowspan/colspan, merge de headers multi-nível
    ▼
cleanup_ocr_text()        # Ruído OCR: espaçamento, símbolos científicos
    │
    ▼
clean_text()              # Remove rodapés, números de página, lixo repetido
    │
    ▼
build_tree()              # Árvore hierárquica: section → paragraph/table
    │
    ▼
compare_quality()         # Métricas: retenção, fidelidade, integridade de tabelas
    │
    ▼
compute_aggregate_score() # Score 0–100 com grade A–F
    │
    ▼
write_html_report()       # Relatório HTML auditável
```

---

## Outputs Gerados

Após um run com `--postprocess`, em `output/postprocess/<parser>/<documento>/`:

| Arquivo | Conteúdo |
|---|---|
| `*.raw.md` | Markdown original do parser |
| `*.normalized.md` | Após normalização Unicode |
| `*.cleaned.md` | **Pronto para RAG** — limpo e estruturado |
| `*.tree.json` | Árvore hierárquica de nós |
| `*.nodes.json` | Lista plana de nós com path de navegação |
| `*.analysis.json` | Estatísticas brutas do raw (headings, tabelas, ruído) |
| `*.quality.json` | Métricas detalhadas de qualidade |
| `*.score.json` | Score agregado 0–100 |
| `*.removed.json` | Auditoria completa de linhas removidas |
| `report.html` | Relatório visual com comparação Raw/Normalized/Cleaned |

Ao final do lote, `output/postprocess/summary.json` agrega todos os
documentos processados e traz o ranking de parsers (`parser_ranking`) e o
`recommended_parser` — é esse arquivo, não o de um documento individual,
que responde "qual parser usar".

---

## Decisão de Parser

O projeto usa um sistema de scoring com 4 dimensões:

| Dimensão | Peso padrão | O que mede |
|---|---|---|
| **Retenção** | 40% | Preservação de conteúdo textual |
| **Ruído** | 30% | Redução de HTML/lixo residual |
| **Tabelas** | 20% | Conversão e integridade de tabelas |
| **Estrutura** | 10% | Headings, captions, footnotes |

> O peso de tabelas é ajustado automaticamente para documentos com muitas tabelas HTML.

---

## Trade-offs Conhecidos

| Aspecto | MinerU | Docling |
|---|---|---|
| Qualidade de prosa | ✅ Melhor | ⚠️ Variável |
| Tabelas nativas | ⚠️ Fraco | ✅ Melhor |
| Tabelas após postprocess | ✅ Restauradas | ✅ Já corretas |
| Velocidade (GPU) | ✅ Rápido | Médio |
| Fórmulas LaTeX | ✅ Bom | Variável |
| Documentos multi-coluna | ⚠️ Pode misturar | ⚠️ Pode misturar |

---

## Requisitos

- Python 3.10+
- CUDA (opcional — GPU acelera MinerU significativamente)
- MinerU: `pip install mineru`
- Docling: `pip install docling`
- Ver `requirements.txt` para dependências completas

---

## Status e Issues Conhecidas

Issues identificadas em revisão de código (correções priorizadas, com
critério de aceite e validação) estão em `implementation_plan.md`. Antes de
considerar o `.cleaned.md` como fonte confiável para produção, conferir se
as tarefas P0/P1 desse documento já foram aplicadas.

---

## Licença

Uso interno / pesquisa.
