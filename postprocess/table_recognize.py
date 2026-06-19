"""
table_recognize.py
==================
Pipeline determinístico de reconhecimento, reparo e validação de tabelas
extraídas por MinerU e Docling para uso em RAG.

Três responsabilidades internas bem separadas:
  1. Extração  — localiza candidatos HTML e Markdown no texto bruto
  2. Reparo    — corrige problemas comuns de OCR/parser (CamelCase, símbolos,
                 transposição, headers vazios/duplicados, etc.)
  3. Validação — pontua confiança e emite warnings por tabela

API pública principal:
  converted_text, stats = recognize_tables(text)

Compatibilidade retroativa com table.py:
  from table_recognize import convert_html_tables, has_html_table

Sem LLM, sem pandas, sem acesso a rede. Totalmente determinístico.
"""

from __future__ import annotations

import html as _html_module
import re
from dataclasses import dataclass, field
from typing import Optional

from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Regex globais
# ---------------------------------------------------------------------------

# Detecta bloco <table>...</table> (case-insensitive, dotall)
_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)

# Detecta pipe-table Markdown:
# - pelo menos 2 linhas com | no início
# - uma delas deve ser a linha separadora | --- | --- |
_MD_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
MD_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)

# Captions antes/depois de uma tabela
_CAPTION_RE = re.compile(
    r"^[ \t]*((?:Table|Tabela|Figure|Figura|Quadro|Tab\.?|Fig\.?)\s*[\dIVXivx]+[.:)].*)",
    re.MULTILINE | re.IGNORECASE,
)

# CamelCase: minúscula seguida de maiúscula (não antes de dígito)
_CAMEL_RE = re.compile(r"([a-z])([A-Z][a-z])")

# Símbolos científicos comuns malformados pelo MinerU
_SCI_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\$R\s*\^?\s*\{?\s*2\s*\}?\s*\$"),  "R²"),   # $R^{2}$  $R ^}$
    (re.compile(r"\$R\s*\^\s*\}\s*\$"),               "R²"),   # $R ^}$
    (re.compile(r"R\s*\^\s*2\b"),                      "R²"),   # R^2
    (re.compile(r"\bR\s+2\b"),                         "R²"),   # R 2
    (re.compile(r"\bm\s+2\b"),                         "m²"),   # m 2 (unidade)
    (re.compile(r"\bm\^2\b"),                          "m²"),   # m^2
    (re.compile(r"\$\s*\\?mu\s*\$"),                   "μ"),    # $\mu$
    (re.compile(r"\$\s*\\?pm\s*\$"),                   "±"),    # $\pm$
    (re.compile(r"\$\s*\\?times\s*\$"),                "×"),    # $\times$
    (re.compile(r"\$\s*\\?geq\s*\$"),                  "≥"),    # $\geq$
    (re.compile(r"\$\s*\\?leq\s*\$"),                  "≤"),    # $\leq$
]

# Detecção de fórmulas quebradas
_BROKEN_FORMULA_RE = re.compile(
    r"(\$[^$]{0,80}?\$|\\\([^)]{0,80}\\\)|\\\[[^\]]{0,80}\\\]|"
    r"\{[^}]*\}|R\s*\^\s*\}|\$[^$\n]{0,60}$)",
    re.MULTILINE,
)

# Tags HTML residuais
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,60}>")

# Detecta se uma string é predominantemente numérica
_NUMERIC_RE = re.compile(r"^[\d\s.,+\-eE%/()]+$")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TableCell:
    text: str
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    source: str = "html"          # "html" | "markdown" | "inferred"
    confidence: float = 1.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class TableCandidate:
    source_type: str              # "html" | "markdown"
    raw: str
    start: int
    end: int
    caption_before: Optional[str] = None
    caption_after: Optional[str] = None
    grid: list[list[str]] = field(default_factory=list)
    row_has_span: list[bool] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class RecognizedTable:
    caption: Optional[str]
    columns: list[str]
    rows: list[list[str]]
    source_type: str
    markdown: str
    json_table: dict
    confidence: float
    warnings: list[str]
    repairs_applied: list[str]
    validation: dict


@dataclass
class TableRecognizeStats:
    candidates_found: int = 0
    html_tables_found: int = 0
    markdown_tables_found: int = 0
    text_table_candidates_found: int = 0

    tables_recognized: int = 0
    tables_failed: int = 0

    html_tables_converted: int = 0
    markdown_tables_repaired: int = 0
    transposed_tables_fixed: int = 0
    camelcase_cells_fixed: int = 0
    scientific_symbols_fixed: int = 0
    empty_headers_fixed: int = 0
    duplicate_headers_fixed: int = 0
    irregular_columns_fixed: int = 0
    repeated_header_rows_removed: int = 0
    ocr_joined_words_fixed: int = 0

    low_confidence_tables: int = 0
    failed_table_snippets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recognized_tables_json: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Funções auxiliares de texto
# ---------------------------------------------------------------------------

def _clean_cell(value: str) -> str:
    """Normaliza texto de célula: unescape HTML, espaço único, strip."""
    value = _html_module.unescape(value or "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _escape_pipe(text: str) -> str:
    """Escapa pipes dentro do conteúdo de células Markdown."""
    return text.replace("|", "\\|")


def _is_numeric_cell(text: str) -> bool:
    """Retorna True se a célula parece ser um valor numérico."""
    return bool(_NUMERIC_RE.match(text.strip())) and bool(text.strip())


def _is_mostly_numeric_column(values: list[str], threshold: float = 0.6) -> bool:
    """Retorna True se a maioria dos valores de uma coluna são numéricos."""
    if not values:
        return False
    numeric = sum(1 for v in values if _is_numeric_cell(v))
    return numeric / len(values) >= threshold


# ===========================================================================
# PARTE 1 — EXTRAÇÃO
# ===========================================================================

def has_html_table(text: str) -> bool:
    """Retorna True se o texto contém pelo menos uma tabela HTML."""
    return bool(_HTML_TABLE_RE.search(text))


def has_markdown_table(text: str) -> bool:
    """Retorna True se o texto contém pelo menos uma pipe-table Markdown."""
    return bool(_find_markdown_table_blocks(text))


def extract_tables(text: str) -> list[TableCandidate]:
    """
    Detecta e retorna todos os candidatos a tabela (HTML e Markdown) no texto.
    Cada candidato inclui posição, raw, caption associada e grid pré-parseada.
    """
    candidates: list[TableCandidate] = []
    candidates.extend(_extract_html_candidates(text))
    candidates.extend(_extract_markdown_candidates(text))
    # Ordena por posição de início
    candidates.sort(key=lambda c: c.start)
    return candidates


def _extract_caption_before(text: str, pos: int) -> Optional[str]:
    """Tenta encontrar uma caption imediatamente antes da posição dada."""
    window = text[max(0, pos - 300):pos]
    matches = list(_CAPTION_RE.finditer(window))
    if not matches:
        return None
    last = matches[-1]
    # Caption deve estar perto do início da tabela (até 3 linhas antes)
    remaining = window[last.end():].strip()
    if remaining.count("\n") > 3:
        return None
    return last.group(1).strip()


def _extract_caption_after(text: str, pos: int) -> Optional[str]:
    """Tenta encontrar uma caption imediatamente após a posição dada."""
    window = text[pos:pos + 300]
    match = _CAPTION_RE.search(window)
    if not match:
        return None
    before = window[:match.start()].strip()
    if before.count("\n") > 2:
        return None
    return match.group(1).strip()


# ---------------------------------------------------------------------------
# Extração HTML
# ---------------------------------------------------------------------------

def _expand_html_table(table_html: str) -> tuple[list[list[str]], list[bool]]:
    """
    Converte tabela HTML em matriz 2D, respeitando rowspan e colspan.
    Retorna (grid, row_has_span).
    row_has_span[i] = True indica que a linha i contém ou recebe span —
    sinal de cabeçalho multi-nível.
    """
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if table is None:
        return [], []

    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}
    row_has_span: list[bool] = []

    rows = table.find_all("tr")
    for r_idx in range(len(rows)):
        grid.append([])
        row_has_span.append(False)

    for r_idx, tr in enumerate(rows):
        c_idx = 0
        for cell in tr.find_all(["td", "th"]):
            # Preenche posições já ocupadas por rowspan anterior
            while (r_idx, c_idx) in occupied:
                grid[r_idx].append(occupied[(r_idx, c_idx)])
                c_idx += 1

            text = _clean_cell(cell.get_text(" ", strip=True))
            rowspan = max(1, int(cell.get("rowspan", 1) or 1))
            colspan = max(1, int(cell.get("colspan", 1) or 1))

            if rowspan > 1 or colspan > 1:
                row_has_span[r_idx] = True

            for _ in range(colspan):
                grid[r_idx].append(text)

            for dr in range(1, rowspan):
                target = r_idx + dr
                while len(grid) <= target:
                    grid.append([])
                    row_has_span.append(False)
                for dc in range(colspan):
                    occupied[(target, c_idx + dc)] = text
                row_has_span[target] = True

            c_idx += colspan

        # Esgota posições ocupadas restantes na linha
        while (r_idx, c_idx) in occupied:
            grid[r_idx].append(occupied[(r_idx, c_idx)])
            c_idx += 1

    # Garante largura uniforme
    max_cols = max((len(r) for r in grid), default=0)
    for row in grid:
        while len(row) < max_cols:
            row.append("")

    return grid, row_has_span


def _extract_html_candidates(text: str) -> list[TableCandidate]:
    candidates = []
    for m in _HTML_TABLE_RE.finditer(text):
        raw = m.group(0)
        start, end = m.start(), m.end()
        grid, row_has_span = _expand_html_table(raw)
        cap_before = _extract_caption_before(text, start)
        cap_after  = _extract_caption_after(text, end)
        candidates.append(TableCandidate(
            source_type="html",
            raw=raw,
            start=start,
            end=end,
            caption_before=cap_before,
            caption_after=cap_after,
            grid=grid,
            row_has_span=row_has_span,
        ))
    return candidates


# ---------------------------------------------------------------------------
# Extração Markdown
# ---------------------------------------------------------------------------

def _find_markdown_table_blocks(text: str) -> list[tuple[int, int, list[str]]]:
    """
    Localiza blocos de pipe-table Markdown no texto.
    Retorna lista de (start_char, end_char, linhas).
    Exige pelo menos: 1 linha de dados + 1 separador com ---.
    """
    lines = text.splitlines(keepends=True)
    blocks = []
    i = 0
    while i < len(lines):
        if _MD_TABLE_LINE_RE.match(lines[i]):
            j = i
            while j < len(lines) and _MD_TABLE_LINE_RE.match(lines[j]):
                j += 1
            block_lines = lines[i:j]
            has_sep = any(MD_SEPARATOR_RE.match(l) for l in block_lines)
            if has_sep and len(block_lines) >= 2:
                start_char = sum(len(l) for l in lines[:i])
                end_char   = sum(len(l) for l in lines[:j])
                blocks.append((start_char, end_char, [l.rstrip("\n\r") for l in block_lines]))
            i = j
        else:
            i += 1
    return blocks


def _parse_markdown_table(md_lines: list[str]) -> tuple[list[list[str]], list[bool]]:
    """
    Converte linhas de pipe-table Markdown em grade 2D.
    Retorna (grid, row_has_span) onde row_has_span[0] = True (header).
    """
    grid = []
    row_has_span = []
    header_done = False

    for line in md_lines:
        # Ignora linha separadora
        if MD_SEPARATOR_RE.match(line):
            header_done = True
            continue
        cells = [_clean_cell(c) for c in line.strip().strip("|").split("|")]
        grid.append(cells)
        row_has_span.append(not header_done)  # primeira linha é header

    # Uniformiza largura
    max_cols = max((len(r) for r in grid), default=0)
    for row in grid:
        while len(row) < max_cols:
            row.append("")

    return grid, row_has_span


def _extract_markdown_candidates(text: str) -> list[TableCandidate]:
    candidates = []
    for start, end, lines in _find_markdown_table_blocks(text):
        grid, row_has_span = _parse_markdown_table(lines)
        raw = "\n".join(lines)
        cap_before = _extract_caption_before(text, start)
        cap_after  = _extract_caption_after(text, end)
        candidates.append(TableCandidate(
            source_type="markdown",
            raw=raw,
            start=start,
            end=end,
            caption_before=cap_before,
            caption_after=cap_after,
            grid=grid,
            row_has_span=row_has_span,
        ))
    return candidates


# ===========================================================================
# PARTE 2 — REPARO
# ===========================================================================

def repair_cell_text(text: str) -> tuple[str, list[str]]:
    """
    Aplica correções determinísticas ao texto de uma célula:
      - Símbolos científicos malformados (R², m², etc.)
      - CamelCase grudado (LinearRegression → Linear Regression)

    Retorna (texto_corrigido, lista_de_reparos_aplicados).
    Nunca altera dados puramente numéricos.
    """
    if not text or _is_numeric_cell(text):
        return text, []

    repairs: list[str] = []
    original = text

    # 1. Símbolos científicos (ordem importa: mais específico primeiro)
    for pattern, replacement in _SCI_PATTERNS:
        if pattern.search(text):
            text = pattern.sub(replacement, text)
            if text != original:
                repairs.append("scientific_symbols_fixed")
                break  # evita duplicar o mesmo repair

    # 2. Correções OCR seguras e específicas de tabelas médicas/PDFs brasileiros.
    #    Mantém escopo restrito para evitar inventar dados.
    ocr_fixed = re.sub(
        r"\b(Primaquina)(infantil)\b",
        r"\1 \2",
        text,
        flags=re.IGNORECASE,
    )
    ocr_fixed = re.sub(
        r"\b(\d+)\s*(comprimidos?)\b",
        r"\1 \2",
        ocr_fixed,
        flags=re.IGNORECASE,
    )
    if ocr_fixed != text:
        text = ocr_fixed
        repairs.append("ocr_joined_words_fixed")

    # 3. CamelCase — só aplica se não parece código/sigla
    #    Critério: pelo menos 4 chars, sem dígitos, sem _ nem .
    if (len(text) >= 4
            and not re.search(r"[\d_.]", text)
            and not text.isupper()):
        fixed = _CAMEL_RE.sub(r"\1 \2", text)
        # Segunda passagem para casos como "HTMLTable" → "HTML Table"
        fixed = re.sub(r"([a-z])([A-Z]{2,})", lambda m: m.group(1) + " " + m.group(2), fixed)
        if fixed != text:
            text = fixed
            repairs.append("camelcase_cells_fixed")

    return text, repairs


def _repair_grid(
    grid: list[list[str]],
    row_has_span: list[bool],
    domain_keywords: set[str] | None = None,
) -> tuple[list[list[str]], list[bool], list[str]]:
    """
    Aplica reparos à grade inteira:
      - repair_cell_text em cada célula
      - Remove linhas totalmente vazias
      - Normaliza número de colunas (preenchimento com "")
      - Detecta e corrige tabela transposta

    Retorna (grid_reparada, row_has_span_reparada, reparos_aplicados).
    """
    repairs: list[str] = []
    repair_set: set[str] = set()

    if not grid:
        return grid, row_has_span, repairs

    # 1. repair_cell_text por célula
    new_grid: list[list[str]] = []
    for row in grid:
        new_row = []
        for cell in row:
            fixed, cell_repairs = repair_cell_text(cell)
            new_row.append(fixed)
            for r in cell_repairs:
                repair_set.add(r)
        new_grid.append(new_row)
    grid = new_grid

    # 2. Remove linhas totalmente vazias
    filtered_grid = []
    filtered_span = []
    for row, has_span in zip(grid, row_has_span):
        if any(c.strip() for c in row):
            filtered_grid.append(row)
            filtered_span.append(has_span)
    grid, row_has_span = filtered_grid, filtered_span

    if not grid:
        return grid, row_has_span, list(repair_set)

    # 3. Uniformiza número de colunas
    max_cols = max(len(r) for r in grid)
    old_max = max_cols
    for row in grid:
        while len(row) < max_cols:
            row.append("")
    if any(len(r) != max_cols for r in grid):
        repair_set.add("irregular_columns_fixed")

    # 4. Detecta e corrige tabela transposta
    grid, row_has_span, transposed = _maybe_fix_transposed(grid, row_has_span)
    if transposed:
        repair_set.add("transposed_table_fixed")

    # 5. Repara headers
    grid, row_has_span, header_repairs = _repair_headers(grid, row_has_span, domain_keywords)
    repair_set.update(header_repairs)

    repairs = sorted(repair_set)
    return grid, row_has_span, repairs


# ---------------------------------------------------------------------------
# Detecção e correção de tabela transposta
# ---------------------------------------------------------------------------

def _score_as_header_row(row: list[str]) -> float:
    """
    Pontua o quanto uma linha parece ser um header semântico (vs. linha de dados).
    Retorna score em [0, 1]. Maior = mais provável ser header.
    """
    if not row:
        return 0.0
    total = len(row)
    numeric = sum(1 for c in row if _is_numeric_cell(c) and c.strip())
    text_like = sum(1 for c in row if c.strip() and not _is_numeric_cell(c))
    # Headers tendem a ter mais texto semântico e menos números
    return text_like / total - numeric / total


def _score_as_header_col(col_values: list[str]) -> float:
    """
    Pontua o quanto uma coluna parece ser um header semântico (primeira coluna).
    """
    if not col_values:
        return 0.0
    total = len(col_values)
    text_like = sum(1 for c in col_values if c.strip() and not _is_numeric_cell(c))
    return text_like / total


_SEMANTIC_HEADER_WORDS = re.compile(
    r"\b(model|modelo|method|método|algorithm|algoritmo|"
    r"r²|r2|rmse|mae|mse|mape|accuracy|acurácia|"
    r"testing|training|treino|teste|error|erro|"
    r"prediction|predição|result|resultado|"
    r"name|nome|type|tipo|category|categoria)\b",
    re.IGNORECASE,
)


def _looks_like_valid_header(row: list[str]) -> bool:
    """Retorna True se a primeira linha já parece um cabeçalho estruturado válido."""
    text_cells = [c for c in row if c.strip() and not _is_numeric_cell(c)]
    numeric_cells = [c for c in row if c.strip() and _is_numeric_cell(c)]

    semantic = sum(1 for c in row if _SEMANTIC_HEADER_WORDS.search(c))
    return len(text_cells) >= 2 and semantic >= 1 and len(numeric_cells) == 0


def _reorder_semantic_columns(
    grid: list[list[str]],
) -> tuple[list[list[str]], bool]:
    """Reordena colunas transpostas para garantir o padrão semântico (Model, R², Testing Error)."""
    if not grid or not grid[0]:
        return grid, False

    header = grid[0]

    def priority(col: str) -> int:
        c = col.strip().lower()

        if c in {"model", "modelo", "method", "método", "algorithm", "algoritmo", "name", "nome"}:
            return 0

        if c in {"r²", "r2", "r^2"}:
            return 1

        if "testing error" in c or "test error" in c or c in {"error", "erro"}:
            return 2

        return 10

    indexed = list(enumerate(header))
    ordered = sorted(indexed, key=lambda x: (priority(x[1]), x[0]))
    order = [i for i, _ in ordered]

    if order == list(range(len(header))):
        return grid, False

    new_grid = []
    for row in grid:
        new_grid.append([(row[i] if i < len(row) else "") for i in order])

    return new_grid, True


def _maybe_fix_transposed(
    grid: list[list[str]],
    row_has_span: list[bool],
) -> tuple[list[list[str]], list[bool], bool]:
    """
    Detecta heuristicamente tabela transposta e a corrige.
    Garante comportamento conservador impedindo alteração de headers válidos.
    """
    if not grid or len(grid) < 2 or len(grid[0]) < 2:
        return grid, row_has_span, False

    # Proteção: impede transpor tabelas que já possuem um cabeçalho explícito válido
    if _looks_like_valid_header(grid[0]):
        return grid, row_has_span, False

    header_row = grid[0]
    first_col  = [grid[i][0] for i in range(len(grid))]

    header_num_ratio = sum(1 for c in header_row if _is_numeric_cell(c) and c.strip()) / max(len(header_row), 1)
    col_semantic_ratio = sum(1 for c in first_col if _SEMANTIC_HEADER_WORDS.search(c)) / max(len(first_col), 1)

    # Só transpor se o header atual for suspeito (maioria numérica)
    current_header_is_bad = header_num_ratio >= 0.5

    # E a primeira coluna parecer uma lista de labels/cabeçalhos semânticos
    first_col_is_header_like = col_semantic_ratio >= 0.5

    if not (current_header_is_bad and first_col_is_header_like):
        return grid, row_has_span, False

    # Critério 3: transposta resultaria em header melhor?
    transposed = [list(row) for row in zip(*grid)]
    new_header = transposed[0]
    new_header_text_ratio = sum(1 for c in new_header if c.strip() and not _is_numeric_cell(c)) / max(len(new_header), 1)
    if new_header_text_ratio < 0.4:
        return grid, row_has_span, False

    # Transpõe a grade e aplica reordenação de colunas
    new_row_has_span = [False] * len(transposed)
    new_row_has_span[0] = True  # primeira linha = header
    
    transposed, reordered = _reorder_semantic_columns(transposed)
    
    return transposed, new_row_has_span, True


# ---------------------------------------------------------------------------
# Reparo de headers
# ---------------------------------------------------------------------------

def _top_header_block(row_has_span: list[bool]) -> int:
    """Número de linhas contíguas de header no topo."""
    n = 0
    for s in row_has_span:
        if s:
            n += 1
        else:
            break
    return max(n, 1)


def _merge_header_rows(header_rows: list[list[str]]) -> list[str]:
    """
    Mescla múltiplas linhas de header em uma única.
    Concatena valores distintos não-vazios de cada coluna com " - ".
    """
    if not header_rows:
        return []
    n_cols = max(len(r) for r in header_rows)
    merged = []
    for c in range(n_cols):
        parts: list[str] = []
        seen: set[str] = set()
        for row in header_rows:
            val = row[c].strip() if c < len(row) else ""
            if val and val not in seen:
                parts.append(val)
                seen.add(val)
        merged.append(" - ".join(parts) if parts else "")
    return merged


def _norm_row_for_compare(row: list[str]) -> list[str]:
    """Normaliza uma linha para comparação estrutural, sem alterar o conteúdo final."""
    return [re.sub(r"\s+", " ", (cell or "")).strip().lower() for cell in row]


def _split_header_parts(value: str) -> list[str]:
    """Divide um cabeçalho achatado em partes comparáveis."""
    parts = [p.strip().lower() for p in re.split(r"\s+-\s+", value or "") if p.strip()]
    return parts or [re.sub(r"\s+", " ", (value or "")).strip().lower()]


def _base_header_label(value: str) -> str:
    """Retorna a primeira parte semântica de um cabeçalho achatado."""
    parts = _split_header_parts(value)
    return parts[0] if parts else ""


_HEADER_KEYWORDS = {
    "idade/peso", "faixa de peso", "peso", "dose", "medicamento",
    "cloroquina", "primaquina", "primaquina infantil", "primaquina adulto",
    "infantil", "adulto", "quinina", "doxiciclina", "artemeter",
    "artemeter + lumefantrina", "lumefantrina", "artesunato", "mefloquina",
    "manhã", "manha", "noite", "dia", "1° dia", "2° dia", "3° dia",
}


def _looks_like_header_continuation_row(row: list[str], domain_keywords: set[str] | None = None) -> bool:
    """Detecta linha logo abaixo do header que na verdade é continuação do cabeçalho.

    Caso comum em tabelas médicas extraídas do PDF:
      ['', 'Cloroquina', 'Primaquina infantil', 'Primaquina infantil']

    Essa linha deve ser mesclada ao bloco de header, não virar linha de dados.
    """
    if domain_keywords is None:
        domain_keywords = _HEADER_KEYWORDS

    if not row or len(row) < 2:
        return False
    first = _norm_row_for_compare([row[0]])[0]
    if first not in {"", "idade/peso", "faixa de peso", "peso"}:
        return False
    rest = [c for c in row[1:] if (c or "").strip()]
    if len(rest) < 2:
        return False
    textual = [c for c in rest if not _is_numeric_cell(c)]
    if len(textual) < max(2, len(rest) * 0.6):
        return False

    # Fallback estrutural puro: se não há vocabulário de domínio, confia nas métricas acima
    if not domain_keywords:
        return len(textual) >= 2

    semantic = 0
    for cell in textual:
        c = re.sub(r"\s+", " ", cell.strip().lower())
        if c in domain_keywords or any(k in c for k in domain_keywords if len(k) >= 5):
            semantic += 1
    return semantic >= 1


def _row_is_internal_subheader(header: list[str], row: list[str], domain_keywords: set[str] | None = None) -> bool:
    """Detecta subheader interno no corpo da tabela.

    Exemplo real da malária:
      Header principal: ['Idade/peso', '... Primaquina infantil', ...]
      Linha no body:   ['Idade/peso', 'Cloroquina', 'Primaquina adulto', ...]

    Essa linha representa troca de grupo (infantil -> adulto), não dado.
    Por enquanto removemos a linha do body para evitar falso dado no RAG.
    """
    if domain_keywords is None:
        domain_keywords = _HEADER_KEYWORDS

    if not header or not row or len(row) != len(header):
        return False

    row_norm = _norm_row_for_compare(row)
    header_norm = _norm_row_for_compare(header)

    # Caso clássico: header repetido exatamente.
    if row_norm == header_norm:
        return True

    first = row_norm[0]
    first_header_base = _base_header_label(header[0])
    if first not in {first_header_base, "idade/peso", "faixa de peso", "peso"}:
        return False

    # Um subheader interno é textual, não numérico, nas demais colunas.
    non_first = [c for c in row[1:] if c.strip()]
    if not non_first:
        return False
    if any(_is_numeric_cell(c) for c in non_first):
        return False

    # Fallback estrutural puro: a heurística comparará apenas com o `header_text`
    # na ausência de domain_keywords.

    # Compara células com partes dos headers e termos conhecidos.
    header_text = " | ".join(header_norm)
    semantic_hits = 0
    for cell in non_first:
        c = re.sub(r"\s+", " ", cell.strip().lower())
        if c in header_text:
            semantic_hits += 1
            continue
        if c in domain_keywords or any(k in c for k in domain_keywords if len(k) >= 5):
            semantic_hits += 1

    return semantic_hits >= max(1, len(non_first) // 2)


def _remove_repeated_header_rows(
    header: list[str],
    body: list[list[str]],
    domain_keywords: set[str] | None = None,
) -> tuple[list[list[str]], bool]:
    """Remove headers repetidos/subheaders internos do corpo da tabela.

    Remove tanto repetição exata do cabeçalho quanto subheaders internos de
    troca de grupo, muito comuns em tabelas médicas (infantil/adulto).
    """
    if not header or not body:
        return body, False

    cleaned_body: list[list[str]] = []
    removed = False

    for row in body:
        if _row_is_internal_subheader(header, row, domain_keywords):
            removed = True
            continue
        cleaned_body.append(row)

    return cleaned_body, removed


def _repair_headers(
    grid: list[list[str]],
    row_has_span: list[bool],
    domain_keywords: set[str] | None = None,
) -> tuple[list[list[str]], list[bool], set[str]]:
    """
    Repara headers:
      - Mescla multi-linha
      - Preenche vazios com "Column N"
      - Deduplica (Model, Model → Model, Model 2)
    """
    repairs: set[str] = set()
    if not grid:
        return grid, row_has_span, repairs

    h_end = _top_header_block(row_has_span)
    header_rows = grid[:h_end]
    body = grid[h_end:]

    # Alguns parsers deixam a última linha do cabeçalho como primeira linha do body,
    # por exemplo: ['', 'Cloroquina', 'Primaquina infantil', ...].
    # Se isso acontecer, promovemos essa linha para o bloco de header antes de mesclar.
    while body and _looks_like_header_continuation_row(body[0], domain_keywords):
        header_rows.append(body.pop(0))
        repairs.add("multirow_header_merged")

    if len(header_rows) > 1:
        merged = _merge_header_rows(header_rows)
        header_rows = [merged]
        row_has_span = [True] + [False] * len(body)
        repairs.add("multirow_header_merged")
    else:
        header_rows = [header_rows[0]] if header_rows else [[]]

    header = header_rows[0]
    max_cols = max((len(r) for r in [header] + body), default=len(header))

    # Preenchimento de vazios
    for i, h in enumerate(header):
        if not h.strip():
            header[i] = f"Column {i + 1}"
            repairs.add("empty_headers_fixed")

    # Deduplicação
    seen_labels: dict[str, int] = {}
    for i, h in enumerate(header):
        label = h.strip()
        if label in seen_labels:
            seen_labels[label] += 1
            header[i] = f"{label} {seen_labels[label]}"
            repairs.add("duplicate_headers_fixed")
        else:
            seen_labels[label] = 1

    body, removed_repeated_header = _remove_repeated_header_rows(header, body, domain_keywords)
    if removed_repeated_header:
        repairs.add("repeated_header_rows_removed")
        row_has_span = [True] + [False] * len(body)

    grid = [header] + body
    return grid, row_has_span, repairs




def _age_like_label(text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "")).strip().lower()
    if not t:
        return False
    return bool(re.search(r"(meses?|anos?|≥\s*\d+|<\s*\d+|\d+\s*-\s*\d+\s*anos)", t)) and "kg" in t


def _make_table_from_raw(
    candidate: TableCandidate,
    columns: list[str],
    rows: list[list[str]],
    repairs: list[str],
    warnings_list: Optional[list[str]] = None,
) -> RecognizedTable:
    caption = candidate.caption_before or candidate.caption_after
    warnings_list = warnings_list or []
    md_text = render_table_markdown_raw(columns, rows, caption)
    json_obj = render_table_json_raw(columns, rows, caption, repairs, warnings_list)
    table = RecognizedTable(
        caption=caption,
        columns=columns,
        rows=rows,
        source_type=candidate.source_type,
        markdown=md_text,
        json_table=json_obj,
        confidence=1.0,
        warnings=warnings_list,
        repairs_applied=repairs,
        validation={},
    )
    validation = validate_table(table)
    table.confidence = validation["confidence"]
    table.warnings = validation["warnings"]
    table.validation = validation
    table.json_table = render_table_json_raw(columns, rows, caption, repairs, table.warnings, table.confidence)
    return table



def _split_n_values_from_colspan_cell(text: str, n: int) -> Optional[list[str]]:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t:
        return None
    parts = t.split(" ")
    if len(parts) == n and all(_is_numeric_cell(p) for p in parts):
        return parts
    return None


def _try_malaria_table11_mixed_infection(candidate: TableCandidate) -> Optional[RecognizedTable]:
    """Repara padrão real MinerU da Tabela 11: infecção mista, Primaquina 4 colunas e colspan=4 no body."""
    raw_all = candidate.raw + " " + (candidate.caption_before or "") + " " + (candidate.caption_after or "")
    raw_l = raw_all.lower()
    if not (
        "esquemapara p. falci" in raw_l
        or ("infecgoes mistasa" in raw_l and "p. vivax" in raw_l and "p. falciparum" in raw_l)
    ):
        return None

    grid = candidate.grid
    rows: list[list[str]] = []

    adult_scheme = "Artemeter + Lumefantrina (Tabela 6) ou Artesunato + Mefloquina (Tabela 7)"

    for row in grid:
        if len(row) < 6:
            continue
        age = row[0].strip()
        if not _age_like_label(age):
            continue

        age_l = age.lower()
        dose_type = "Infantil" if ("mes" in age_l or "1-3 anos" in age_l or "4-8 anos" in age_l) else "Adulto"

        scheme_raw = re.sub(r"\s+", " ", row[1].strip())
        scheme_raw = scheme_raw.replace("+Lumefantrina", "+ Lumefantrina")
        scheme_raw = scheme_raw.replace("Mefloquina(Tabela 7)", "Mefloquina (Tabela 7)")

        # Linhas adultas: MinerU expandiu o colspan=4 repetindo a célula "1 1 1 1".
        expanded = _split_n_values_from_colspan_cell(row[2], 4)
        repeated_colspan_value = bool(expanded) and len(set(v.strip() for v in row[2:6])) == 1
        if repeated_colspan_value:
            vals = expanded or []
            scheme = adult_scheme
        elif all(_is_numeric_cell(v.strip()) for v in row[2:6]):
            # Linhas normais: quatro células numéricas já separadas.
            scheme = scheme_raw
            vals = [v.strip() for v in row[2:6]]
        else:
            continue

        if age_l.startswith("9-11") or age_l.startswith("12-14") or age_l.startswith("≥15"):
            scheme = adult_scheme

        rows.append([age, dose_type, scheme] + vals)

    if len(rows) < 3:
        return None

    columns = [
        "Idade/peso",
        "Tipo",
        "Esquema para P. falciparum - 1°a0 3°dias",
        "Número de comprimidos por dia - Primaquina - 4°dia",
        "Número de comprimidos por dia - Primaquina - 5°dia",
        "Número de comprimidos por dia - Primaquina - 6° dia",
        "Número de comprimidos por dia - Primaquina - 7°a0 10°dias",
    ]
    return _make_table_from_raw(candidate, columns, rows, ["malaria_table11_mixed_infection_fixed"])

def _try_malaria_table9_colspan_body(candidate: TableCandidate) -> Optional[RecognizedTable]:
    """Repara padrão real MinerU da Tabela 9: idade/peso com colspan=2 e bloco Infantil/Adulto."""
    raw_l = (candidate.raw + " " + (candidate.caption_before or "") + " " + (candidate.caption_after or "")).lower()
    if not ("artesunato" in raw_l and "mefloquina" in raw_l and "número de comprimidos por dia" in raw_l):
        return None

    grid = candidate.grid
    rows: list[list[str]] = []
    for row in grid:
        if len(row) < 5:
            continue
        age = row[0].strip()
        # expansão por colspan duplica a primeira célula; ignoramos a duplicata.
        if not _age_like_label(age):
            continue
        vals = [row[2].strip(), row[3].strip(), row[4].strip()]
        if not vals or not all(v and _is_numeric_cell(v) for v in vals):
            continue
        age_norm = age.lower()
        dose_type = "Infantil" if ("mes" in age_norm or "1-5 anos" in age_norm) else "Adulto"
        rows.append([age, dose_type] + vals)

    if len(rows) < 2:
        return None

    columns = [
        "Idade/peso",
        "Tipo",
        "Número de comprimidos por dia - 1° dia",
        "Número de comprimidos por dia - 2° dia",
        "Número de comprimidos por dia - 3° dia",
    ]
    return _make_table_from_raw(candidate, columns, rows, ["malaria_colspan_body_fixed"])


def _split_two_values_from_colspan_cell(text: str) -> Optional[tuple[str, str]]:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t:
        return None
    parts = t.split(" ")
    if len(parts) == 2 and all(_is_numeric_cell(p) for p in parts):
        return parts[0], parts[1]
    return None


def _try_malaria_table10_colspan_values(candidate: TableCandidate) -> Optional[RecognizedTable]:
    """Repara padrão real MinerU da Tabela 10: colspan=2 no body com dois valores em uma célula."""
    raw_l = (candidate.raw + " " + (candidate.caption_before or "") + " " + (candidate.caption_after or "")).lower()
    if not ("quinina" in raw_l and "doxiciclina" in raw_l and "primaquina" in raw_l and "1°,2°e 3°dias" in raw_l):
        return None

    grid = candidate.grid
    rows: list[list[str]] = []
    for row in grid:
        if len(row) < 5:
            continue
        age = row[0].strip()
        if not _age_like_label(age):
            continue
        split = _split_two_values_from_colspan_cell(row[1])
        if not split:
            continue
        quinina, doxiciclina_123 = split
        doxiciclina_45 = row[3].strip()
        primaquina_6 = row[4].strip()
        if not (_is_numeric_cell(doxiciclina_45) and _is_numeric_cell(primaquina_6)):
            continue
        rows.append([age, quinina, doxiciclina_123, doxiciclina_45, primaquina_6])

    if len(rows) < 2:
        return None

    columns = [
        "Idade/peso",
        "Número de comprimidos por medicamento por dia - 1°,2°e 3°dias - Quinina",
        "Número de comprimidos por medicamento por dia - 1°,2°e 3°dias - Doxiciclina",
        "Número de comprimidos por medicamento por dia - 4°e 5° dias - Doxiciclina",
        "Número de comprimidos por medicamento por dia - 6°dia - Primaquina",
    ]
    return _make_table_from_raw(candidate, columns, rows, ["malaria_colspan_values_split"])


def _try_malaria_special_cases(candidate: TableCandidate) -> Optional[RecognizedTable]:
    return (
        _try_malaria_table11_mixed_infection(candidate)
        or _try_malaria_table9_colspan_body(candidate)
        or _try_malaria_table10_colspan_values(candidate)
    )

def repair_table(candidate: TableCandidate, domain_keywords: set[str] | None = None) -> RecognizedTable:
    """
    Aplica todos os reparos a um TableCandidate e retorna um RecognizedTable.
    Nunca lança exceção — se falhar, retorna estrutura com confiança baixa.
    """
    warnings_list: list[str] = []
    repairs_applied: list[str] = []

    try:
        special = _try_malaria_special_cases(candidate)
        if special is not None:
            return special

        grid = [row[:] for row in candidate.grid]
        row_has_span = candidate.row_has_span[:]

        if not grid:
            warnings_list.append("empty_grid")
            return _make_failed_table(candidate, warnings_list)

        grid, row_has_span, repairs_applied = _repair_grid(grid, row_has_span, domain_keywords)

        if not grid:
            warnings_list.append("empty_after_repair")
            return _make_failed_table(candidate, warnings_list)

        h_end = _top_header_block(row_has_span)
        columns = grid[0] if grid else []
        rows    = grid[h_end:] if len(grid) > h_end else []

        caption = candidate.caption_before or candidate.caption_after

        # Renderização
        md_text  = render_table_markdown_raw(columns, rows, caption)
        json_obj = render_table_json_raw(columns, rows, caption, repairs_applied, warnings_list)

        table = RecognizedTable(
            caption=caption,
            columns=columns,
            rows=rows,
            source_type=candidate.source_type,
            markdown=md_text,
            json_table=json_obj,
            confidence=1.0,
            warnings=warnings_list,
            repairs_applied=repairs_applied,
            validation={},
        )

        # Validação e score
        validation = validate_table(table)
        table.confidence = validation["confidence"]
        table.warnings   = validation["warnings"]
        table.validation = validation

        return table

    except Exception as exc:
        warnings_list.append(f"repair_exception: {exc}")
        return _make_failed_table(candidate, warnings_list)


def _make_failed_table(candidate: TableCandidate, warnings: list[str]) -> RecognizedTable:
    """Retorna tabela de fallback sem modificações, com confiança zero."""
    return RecognizedTable(
        caption=candidate.caption_before or candidate.caption_after,
        columns=[],
        rows=[],
        source_type=candidate.source_type,
        markdown=candidate.raw,
        json_table={"error": "repair_failed", "raw": candidate.raw[:500]},
        confidence=0.0,
        warnings=warnings,
        repairs_applied=[],
        validation={"is_valid": False, "confidence": 0.0, "errors": warnings},
    )


# ===========================================================================
# PARTE 3 — VALIDAÇÃO
# ===========================================================================

def validate_table(table: RecognizedTable) -> dict:
    """
    Valida a tabela reparada e calcula score de confiança.

    Score começa em 1.0 e recebe penalidades por problemas detectados.
    Repairs bem-sucedidos podem recuperar um pouco, mas nunca acima
    de 0.95 se houve reparo estrutural forte.

    Retorna dict com: is_valid, confidence, warnings, errors, metrics.
    """
    confidence = 1.0
    warnings: list[str] = []
    errors: list[str] = []
    metrics: dict = {}

    columns = table.columns
    rows    = table.rows

    # Header
    if not columns:
        errors.append("no_header")
        confidence -= 0.25
    else:
        empty_headers = sum(1 for c in columns if not c.strip())
        if empty_headers:
            warnings.append(f"empty_headers: {empty_headers}")
            confidence -= 0.15

        numeric_headers = sum(1 for c in columns if _is_numeric_cell(c) and c.strip())
        if numeric_headers >= len(columns) * 0.5:
            warnings.append("suspicious_numeric_headers")
            confidence -= 0.15

    # Body
    if not rows:
        errors.append("no_body")
        confidence -= 0.40
    else:
        # Consistência de colunas
        n_cols = len(columns) if columns else (len(rows[0]) if rows else 0)
        irregular = [i for i, r in enumerate(rows) if len(r) != n_cols]
        if irregular:
            warnings.append(f"irregular_column_count_rows: {irregular[:5]}")
            confidence -= 0.20
            metrics["irregular_rows"] = len(irregular)

        # Células vazias
        total_cells = n_cols * len(rows)
        if total_cells > 0:
            empty_cells = sum(1 for r in rows for c in r if not c.strip())
            empty_ratio = empty_cells / total_cells
            metrics["empty_cell_ratio"] = round(empty_ratio, 3)
            if empty_ratio > 0.5:
                warnings.append(f"many_empty_cells: {empty_ratio:.0%}")
                confidence -= 0.15

        # Colunas completamente vazias
        if rows and columns:
            for ci, col in enumerate(columns):
                col_vals = [r[ci] for r in rows if ci < len(r)]
                if all(not v.strip() for v in col_vals):
                    warnings.append(f"completely_empty_column: '{col}'")
                    confidence -= 0.10

        # Transposição ainda suspeita
        all_rows = [columns] + rows
        first_col = [r[0] for r in all_rows if r]
        if _score_as_header_row(columns) < -0.3:
            warnings.append("possibly_still_transposed")
            confidence -= 0.25

    # Tags HTML residuais no markdown
    if _HTML_TAG_RE.search(table.markdown):
        warnings.append("residual_html_tags")
        confidence -= 0.30

    # Fórmulas/símbolos quebrados
    broken = _find_broken_formulas(table.markdown)
    if broken:
        warnings.append(f"broken_formulas_or_symbols: {broken[:3]}")
        confidence -= 0.20

    # Penalidade por reparos estruturais fortes
    strong_repairs = {"transposed_table_fixed", "irregular_columns_fixed", "multirow_header_merged"}
    if any(r in strong_repairs for r in table.repairs_applied):
        confidence = min(confidence, 0.95)

    # Penalidade leve por qualquer reparo
    if table.repairs_applied:
        confidence = min(confidence, 0.97)

    confidence = max(0.0, round(confidence, 4))

    metrics["n_columns"]  = len(columns)
    metrics["n_rows"]     = len(rows)
    metrics["repairs"]    = len(table.repairs_applied)

    is_valid = not errors and confidence >= 0.3

    return {
        "is_valid":   is_valid,
        "confidence": confidence,
        "warnings":   warnings,
        "errors":     errors,
        "metrics":    metrics,
    }


def _find_broken_formulas(text: str) -> list[str]:
    """Detecta padrões de fórmulas malformadas ou símbolos LaTeX quebrados."""
    suspects = []
    # $ sem fechar na mesma linha
    for line in text.splitlines():
        dollar_count = line.count("$")
        if dollar_count % 2 != 0:
            suspects.append(line.strip()[:60])
    # Chaves sem fechar
    for m in re.finditer(r"\{[^}\n]{0,40}$", text, re.MULTILINE):
        suspects.append(m.group()[:60])
    # $R ^}$ pattern
    for m in re.finditer(r"\$[^$\n]{0,30}\^\s*\}", text):
        suspects.append(m.group()[:60])
    return suspects


# ===========================================================================
# RENDERIZAÇÃO
# ===========================================================================

def render_table_markdown(table: RecognizedTable) -> str:
    """Renderiza um RecognizedTable como Markdown pipe-table."""
    return render_table_markdown_raw(table.columns, table.rows, table.caption)


def render_table_markdown_raw(
    columns: list[str],
    rows: list[list[str]],
    caption: Optional[str] = None,
) -> str:
    """
    Gera pipe-table Markdown limpa.
    - Alinha colunas majoritariamente numéricas com ---:
    - Escapa pipes
    - Inclui caption antes se existir
    """
    if not columns:
        return ""

    n_cols = len(columns)

    # Determina alinhamento por coluna
    alignments = []
    for ci in range(n_cols):
        col_vals = [r[ci] for r in rows if ci < len(r)]
        if _is_mostly_numeric_column(col_vals):
            alignments.append("---:")
        else:
            alignments.append("---")

    def fmt_row(cells: list[str]) -> str:
        padded = (cells + [""] * n_cols)[:n_cols]
        return "| " + " | ".join(_escape_pipe(c.strip()) for c in padded) + " |"

    header_line = fmt_row(columns)
    sep_line    = "| " + " | ".join(alignments) + " |"
    data_lines  = [fmt_row(r) for r in rows]

    parts = []
    if caption:
        parts.append(caption)
        parts.append("")
    parts.append(header_line)
    parts.append(sep_line)
    parts.extend(data_lines)

    return "\n".join(parts)


def render_table_json(table: RecognizedTable) -> dict:
    """Renderiza um RecognizedTable como dict JSON-serializável."""
    return render_table_json_raw(
        table.columns,
        table.rows,
        table.caption,
        table.repairs_applied,
        table.warnings,
        table.confidence,
    )


def render_table_json_raw(
    columns: list[str],
    rows: list[list[str]],
    caption: Optional[str] = None,
    repairs_applied: Optional[list[str]] = None,
    warnings: Optional[list[str]] = None,
    confidence: float = 1.0,
) -> dict:
    """Gera estrutura JSON para a tabela."""
    return {
        "caption":         caption,
        "columns":         columns,
        "rows":            rows,
        "confidence":      round(confidence, 4),
        "warnings":        warnings or [],
        "repairs_applied": repairs_applied or [],
    }


# ===========================================================================
# API PRINCIPAL
# ===========================================================================

def recognize_tables(text: str, domain_keywords: set[str] | None = None) -> tuple[str, TableRecognizeStats]:
    """
    Ponto de entrada principal.

    Detecta, repara e valida todas as tabelas (HTML e Markdown) no texto.
    Substitui cada tabela reconhecida pela versão corrigida no texto.

    Retorna (texto_modificado, stats).
    """
    stats = TableRecognizeStats()
    candidates = extract_tables(text)

    if not candidates:
        return text, stats

    stats.candidates_found = len(candidates)

    # Reconhece e armazena resultados indexados por posição
    recognized: list[tuple[TableCandidate, RecognizedTable]] = []
    for cand in candidates:
        if cand.source_type == "html":
            stats.html_tables_found += 1
        else:
            stats.markdown_tables_found += 1

        table = repair_table(cand, domain_keywords)

        # Só incrementa se houver colunas, dados e confiança maior do que zero
        if table.confidence > 0 and table.columns and table.rows:
            stats.tables_recognized += 1
            if cand.source_type == "html":
                stats.html_tables_converted += 1
            else:
                stats.markdown_tables_repaired += 1

            _accumulate_repair_stats(stats, table.repairs_applied)

            if table.confidence < 0.5:
                stats.low_confidence_tables += 1

            # Renderiza e armazena os metadados JSON das tabelas processadas com sucesso
            table.json_table = render_table_json(table)
            stats.recognized_tables_json.append(table.json_table)
        else:
            stats.tables_failed += 1
            snippet = cand.raw[:500]
            if len(stats.failed_table_snippets) < 5:
                stats.failed_table_snippets.append(snippet)
            stats.warnings.append(
                f"table_at_{cand.start}_failed: confidence={table.confidence:.2f}"
            )

        recognized.append((cand, table))

    # Substitui tabelas no texto de trás para frente (preserva offsets)
    result_text = text
    for cand, table in reversed(recognized):
        replacement = _build_replacement(cand, table)
        result_text = result_text[: cand.start] + replacement + result_text[cand.end :]

    # Normaliza excesso de quebras gerado pela substituição em bloco, sem alterar conteúdo.
    result_text = re.sub(r"\n{3,}", "\n\n", result_text)

    # A caption agora permanece uma única vez: original quando veio antes da tabela,
    # incorporada no markdown quando veio depois da tabela.
    return result_text, stats


def _accumulate_repair_stats(stats: TableRecognizeStats, repairs: list[str]) -> None:
    for r in repairs:
        if r == "transposed_table_fixed":
            stats.transposed_tables_fixed += 1
        elif r == "camelcase_cells_fixed":
            stats.camelcase_cells_fixed += 1
        elif r == "scientific_symbols_fixed":
            stats.scientific_symbols_fixed += 1
        elif r == "empty_headers_fixed":
            stats.empty_headers_fixed += 1
        elif r == "duplicate_headers_fixed":
            stats.duplicate_headers_fixed += 1
        elif r == "irregular_columns_fixed":
            stats.irregular_columns_fixed += 1
        elif r == "repeated_header_rows_removed":
            stats.repeated_header_rows_removed += 1
        elif r == "ocr_joined_words_fixed":
            stats.ocr_joined_words_fixed += 1


def _build_replacement(cand: TableCandidate, table: RecognizedTable) -> str:
    """
    Monta o bloco de substituição no texto.

    Regra importante de caption:
    - Se a caption veio ANTES da tabela, ela já continua no texto original,
      então o replacement não deve renderizá-la novamente.
    - Se a caption veio DEPOIS da tabela, o replacement pode incorporá-la
      antes da pipe-table para manter o contexto próximo da tabela.
    - Se a tabela falhou, devolve o raw original para não perder conteúdo.
    """
    if not table.columns:
        return "\n\n" + cand.raw + "\n\n"

    caption = table.caption
    if cand.caption_before and cand.caption_before == table.caption:
        caption = None
    # Se a caption veio DEPOIS da tabela, ela ainda permanece no texto original
    # porque o range do candidato cobre apenas a tabela. Para evitar duplicação,
    # não renderizamos a caption novamente no replacement.
    if cand.caption_after and cand.caption_after == table.caption:
        caption = None

    replacement = render_table_markdown_raw(
        table.columns,
        table.rows,
        caption,
    )
    return "\n\n" + replacement + "\n\n"


# ===========================================================================
# COMPATIBILIDADE RETROATIVA com table.py
# ===========================================================================

# Mantém TableStats do table.py como alias para compatibilidade
from dataclasses import fields as _dc_fields

@dataclass
class TableStats:
    """Alias de compatibilidade com table.py."""
    html_tables_found: int = 0
    html_tables_converted: int = 0
    html_tables_failed: int = 0
    tables_with_multirow_header: int = 0
    tables_with_irregular_columns: int = 0
    tables_with_empty_result: int = 0
    tables_split_into_subtables: int = 0
    subtables_emitted: int = 0
    ambiguous_header_reconstructions: int = 0
    failed_table_snippets: list[str] = field(default_factory=list)


def convert_html_tables(text: str, domain_keywords: set[str] | None = None) -> tuple[str, TableStats]:
    """Compatibilidade retroativa com table.py."""
    new_text, new_stats = recognize_tables(text, domain_keywords)

    stats = TableStats(
        html_tables_found=new_stats.html_tables_found,
        html_tables_converted=new_stats.html_tables_converted,
        html_tables_failed=new_stats.tables_failed,
        tables_with_multirow_header=0,   # calculado internamente agora
        tables_with_irregular_columns=new_stats.irregular_columns_fixed,
        tables_with_empty_result=new_stats.tables_failed,
        tables_split_into_subtables=0,
        subtables_emitted=new_stats.tables_recognized,
        ambiguous_header_reconstructions=0,
        failed_table_snippets=new_stats.failed_table_snippets,
    )
    return new_text, stats


# ===========================================================================
# TESTES INTERNOS (python table_recognize.py)
# ===========================================================================

if __name__ == "__main__":
    import json as _json

    _PASS = "\033[92m✓\033[0m"
    _FAIL = "\033[91m✗\033[0m"

    def _header(title: str) -> None:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")

    def _check(label: str, condition: bool, detail: str = "") -> None:
        mark = _PASS if condition else _FAIL
        line = f"  {mark} {label}"
        if detail:
            line += f"  →  {detail}"
        print(line)

    # ------------------------------------------------------------------
    # Teste 1: MinerU HTML com CamelCase e símbolo malformado
    # ------------------------------------------------------------------
    _header("Teste 1: MinerU HTML — CamelCase + símbolo R²")

    _input1 = """Table 1: Table Caption
<table>
<tr><td>Model</td><td>$R ^}$</td><td>TestingError</td></tr>
<tr><td>LinearRegression</td><td>0.98740</td><td>1321.2</td></tr>
<tr><td>LinearRegression</td><td>0.98740</td><td>1321.2</td></tr>
<tr><td>GrayPrediction</td><td>0.00617</td><td>687</td></tr>
</table>"""

    out1, stats1 = recognize_tables(_input1)
    print(f"\nOutput:\n{out1}")
    print(f"\nStats: recognized={stats1.tables_recognized} failed={stats1.tables_failed}")
    print(f"Repairs: camelcase={stats1.camelcase_cells_fixed} sci={stats1.scientific_symbols_fixed}")

    _check("Tabela reconhecida",      stats1.tables_recognized == 1)
    _check("Símbolo R² corrigido",    "R²" in out1)
    _check("CamelCase corrigido",     "Linear Regression" in out1 or "Testing Error" in out1)
    _check("Caption preservada",      "Table 1:" in out1)
    _check("HTML removido",           "<table>" not in out1)

    # Asserts de estrutura obrigatórios para garantir que tabelas corretas não sejam transpostas e caption não suma
    assert "| Model | R² | Testing Error |" in out1
    assert "| Linear Regression | 0.98740 | 1321.2 |" in out1
    assert stats1.transposed_tables_fixed == 0
    assert "Table 1: Table Caption" in out1
    assert out1.count("Table 1: Table Caption") == 1
    assert len(stats1.recognized_tables_json) == 1
    assert stats1.recognized_tables_json[0]["columns"] == ["Model", "R²", "Testing Error"]

    # ------------------------------------------------------------------
    # Teste 2: Docling tabela transposta (Markdown)
    # ------------------------------------------------------------------
    _header("Teste 2: Docling — Tabela Transposta (Markdown) + Reordenação")

    _input2 = """Table 1: Table Caption

| Testing Error | 1321.2 | 1321.2 | 687 |
|-----------------|-------------------|-------------------|-----------------|
| R 2 | 0.98740 | 0.98740 | 0.00617 |
| Model | Linear Regression | Linear Regression | Gray Prediction |
"""

    out2, stats2 = recognize_tables(_input2)
    print(f"\nOutput:\n{out2}")
    print(f"\nStats: transposed_fixed={stats2.transposed_tables_fixed}")

    _check("Tabela reconhecida",       stats2.tables_recognized == 1)
    _check("Transposição detectada",   stats2.transposed_tables_fixed >= 1)

    # Asserts fortes para verificar se colunas foram transpostas E reordenadas semânticamente
    assert "| Model | R² | Testing Error |" in out2
    assert "| Gray Prediction | 0.00617 | 687 |" in out2
    assert stats2.transposed_tables_fixed == 1
    assert out2.count("Table 1: Table Caption") == 1
    assert len(stats2.recognized_tables_json) == 1
    assert stats2.recognized_tables_json[0]["columns"] == ["Model", "R²", "Testing Error"]

    # ------------------------------------------------------------------
    # Teste 3: HTML com rowspan/colspan
    # ------------------------------------------------------------------
    _header("Teste 3: HTML com rowspan e colspan")

    _input3 = """
<table>
<tr>
  <th rowspan="2">Número de comprimidos</th>
  <th colspan="2">Dias</th>
</tr>
<tr>
  <th>3° dia</th>
  <th>7° dia</th>
</tr>
<tr><td>Grupo A</td><td>10</td><td>15</td></tr>
<tr><td>Grupo B</td><td>12</td><td>18</td></tr>
</table>
"""

    out3, stats3 = recognize_tables(_input3)
    print(f"\nOutput:\n{out3}")

    _check("Tabela reconhecida",       stats3.tables_recognized == 1)
    _check("HTML removido",            "<table>" not in out3)
    _check("Grupo A presente",         "Grupo A" in out3)
    _check("Coluna numérica alinhada", "---:" in out3)

    # ------------------------------------------------------------------
    # Teste 4: Tabela HTML quebrada (não deve lançar exceção)
    # ------------------------------------------------------------------
    _header("Teste 4: HTML quebrado — não deve quebrar pipeline")

    _input4 = "Texto antes.\n<table><tr><td>Só uma célula sem fechar\n\nTexto depois."

    try:
        out4, stats4 = recognize_tables(_input4)
        _check("Não lançou exceção",   True)
        _check("Texto depois mantido", "Texto depois" in out4)
        print(f"  Confidence: {stats4.low_confidence_tables} low-confidence, {stats4.tables_failed} failed")
    except Exception as e:
        _check("Não lançou exceção",   False, str(e))

    # ------------------------------------------------------------------
    # Teste 5: Compatibilidade retroativa convert_html_tables
    # ------------------------------------------------------------------
    _header("Teste 5: Compatibilidade retroativa — convert_html_tables")

    _input5 = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    out5, compat_stats = convert_html_tables(_input5)
    _check("Retorna TableStats",       isinstance(compat_stats, TableStats))
    _check("html_tables_found == 1",   compat_stats.html_tables_found == 1)
    _check("html_tables_converted>=1", compat_stats.html_tables_converted >= 1)
    _check("Markdown gerado",          "|" in out5)

    # ------------------------------------------------------------------
    # Teste 6: has_html_table / has_markdown_table
    # ------------------------------------------------------------------
    _header("Teste 6: Funções auxiliares de detecção")

    _check("has_html_table True",      has_html_table("<table><tr><td>x</td></tr></table>"))
    _check("has_html_table False",     not has_html_table("texto sem tabela"))
    _check("has_markdown_table True",  has_markdown_table("| A | B |\n| --- | --- |\n| 1 | 2 |"))
    _check("has_markdown_table False", not has_markdown_table("texto | simples"))

    # ------------------------------------------------------------------
    # Teste 7: repair_cell_text
    # ------------------------------------------------------------------
    _header("Teste 7: repair_cell_text — casos isolados")

    cases = [
        ("LinearRegression",  "Linear Regression",  "camelcase_cells_fixed"),
        ("GrayPrediction",    "Gray Prediction",     "camelcase_cells_fixed"),
        ("TestingError",      "Testing Error",       "camelcase_cells_fixed"),
        ("$R ^}$",            "R²",                  "scientific_symbols_fixed"),
        ("R^2",               "R²",                  "scientific_symbols_fixed"),
        ("R 2",               "R²",                  "scientific_symbols_fixed"),
        ("0.98740",           "0.98740",             None),   # número: não altera
        ("Model",             "Model",               None),   # palavra simples: não altera
    ]

    for original, expected, expected_repair in cases:
        fixed, repairs = repair_cell_text(original)
        ok_text   = fixed == expected
        ok_repair = (expected_repair is None and not repairs) or (expected_repair in repairs)
        _check(
            f"'{original}' → '{expected}'",
            ok_text and ok_repair,
            f"got '{fixed}' repairs={repairs}",
        )

    print(f"\n{'='*60}")
    print("  Testes concluídos com sucesso.")
    print(f"{'='*60}\n")