from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

# ---------------------------------------------------------------------------
# Segurança estrutural
# ---------------------------------------------------------------------------

TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
CODE_FENCE_RE = re.compile(r"^\s*(```|~~~)")

STRUCTURAL_CODE_LINE_RE = re.compile(r"^\s*(?:[{}\[\]],?|[{}\[\]]+)\s*$")
JSON_KEY_RE = re.compile(r'^\s*["\']?[A-Za-z_][\w\-]*["\']?\s*:\s*.+')
ASSIGNMENT_RE = re.compile(r"^\s*[A-Za-z_][\w\-]*\s*=\s*(?:\{|\[|.+)")
ENDPOINT_RE = re.compile(r"^\s*(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/\S+", re.I)

ISO_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+\-]\d{2}:\d{2})?\b")
SCOPE_RE = re.compile(r"\b[A-Za-z_][\w\-]*:[A-Za-z_*][\w\-*.]*\b")
URL_OR_PATH_RE = re.compile(r"(?:https?://|/api/|[A-Za-z]:\\|\\\\|\./|\.\./|/[A-Za-z0-9_{}\-./]+)")
SNAKE_OR_ID_RE = re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b")
CAMEL_OR_PASCAL_RE = re.compile(r"\b[A-Z]?[a-z]+[A-Z][A-Za-z0-9]*\b")
VERSION_OR_MODEL_RE = re.compile(r"\bv?\d+(?:\.\d+){0,3}[A-Za-z0-9_\-]*\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[A-Z0-9_\-]*[A-Z0-9])?\b")
INLINE_CODE_RE = re.compile(r"`[^`]+`")
HTML_ENTITY_RE = re.compile(r"&(?:quot|amp|lt|gt|apos|#\d+|#x[0-9A-Fa-f]+);")

# Sinal genérico de linha/célula técnica. Não é lista de domínio; são padrões formais.
TECH_SIGNAL_RE = re.compile(
    r"(" 
    r"[A-Za-z]+[A-Z][A-Za-z0-9]*"        # camelCase / PascalCase
    r"|[A-Za-z]+_[A-Za-z0-9_]+"          # snake_case / ids
    r"|[A-Z]{2,}[A-Z0-9_\-]*"            # siglas
    r"|\b\w+[:/]\w+"                    # scopes/paths simples
    r"|/api/|https?://|\{id\}|\{[^}]+\}" # endpoints/placeholders
    r"|\d{4}-\d{2}-\d{2}T"              # timestamp ISO
    r")"
)

# ---------------------------------------------------------------------------
# Regras genéricas
# ---------------------------------------------------------------------------

Rule = tuple[str, re.Pattern[str], str | Callable[[re.Match[str]], str]]

BASE_RULES: list[Rule] = [
    ("nbsp_to_space", re.compile(r"\u00a0"), " "),
    ("soft_hyphen_removed", re.compile(r"\u00ad"), ""),
    ("zero_width_removed", re.compile(r"[\u200b\u200c\u200d\ufeff]"), ""),
]

# Regras seguras para prosa comum. Evitam correção por dicionário/palavra.
PROSE_RULES: list[Rule] = [
    ("bullet_spacing", re.compile(r"^(\s*[-–—*+•])(?=\S)", re.M), r"\1 "),
    ("numbered_list_spacing", re.compile(r"^(\s*\d+[.)])(?=\S)", re.M), r"\1 "),
    ("space_after_comma_between_letters", re.compile(r",(?=[A-Za-zÀ-ÖØ-öø-ÿ])"), ", "),
    ("space_after_semicolon_between_letters", re.compile(r";(?=[A-Za-zÀ-ÖØ-öø-ÿ])"), "; "),
    ("paren_conjunction_spacing", re.compile(r"\)(?=(?:e|ou)\b)", re.I), ") "),
    ("degree_day_spacing", re.compile(r"(\d+°)\s*(dia|dias)\b", re.I), r"\1 \2"),
    ("ordinal_range_a0_days", re.compile(r"(\d+°)\s*a[0o]\s*(\d+°)\s*(dias?)", re.I), r"\1 ao \2 \3"),
    ("ordinal_range_a0", re.compile(r"(\d+°)\s*a[0o]\s*(\d+°)", re.I), r"\1 ao \2"),
    ("duplicated_degree", re.compile(r"(\d+°)°+(\s*(?:dia|dias)\b)", re.I), r"\1\2"),
    ("apostrophe_between_letters", re.compile(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])['’](?=[A-Za-zÀ-ÖØ-öø-ÿ])"), " "),
    ("collapse_spaces", re.compile(r"[ \t]{2,}"), " "),
]

# Regras permitidas em linhas/células técnicas. Não mexem em ':', '/', '_', CamelCase,
# PascalCase, timestamps, endpoints, ids, modelos, paths ou nomes de bibliotecas.
TECH_SAFE_RULES: list[Rule] = [
    ("degree_day_spacing", re.compile(r"(\d+°)\s*(dia|dias)\b", re.I), r"\1 \2"),
    ("ordinal_range_a0_days", re.compile(r"(\d+°)\s*a[0o]\s*(\d+°)\s*(dias?)", re.I), r"\1 ao \2 \3"),
    ("ordinal_range_a0", re.compile(r"(\d+°)\s*a[0o]\s*(\d+°)", re.I), r"\1 ao \2"),
    ("duplicated_degree", re.compile(r"(\d+°)°+(\s*(?:dia|dias)\b)", re.I), r"\1\2"),
]

# Reparos genéricos para splits técnicos comuns gerados por OCR/parser.
# Não são palavras de um PDF específico: são padrões formais de tokens técnicos.
TECH_REPAIR_RULES: list[Rule] = [
    # OCR l -> 1 e O -> 0 apenas se rodeado de números (Context Window estrita)
    (
        "fix_l_to_1_in_numeric_context",
        re.compile(r"(?<=\d)\s*l\s*(?=\d)"),
        r" 1 ",
    ),
    (
        "fix_O_to_0_in_numeric_context",
        re.compile(r"(?<=\d)O(?=\d)"),
        r"0",
    ),
    # Postgre SQL -> PostgreSQL, Timescale DB -> TimescaleDB, Foo API -> FooAPI.
    # Lookbehind negativo para evitar falsos positivos em português (ex: "Fundo da API", "Ministério da Saúde SQL")
    (
        "merge_word_with_technical_acronym_suffix",
        re.compile(r"(?<!\bda )(?<!\bdo )(?<!\bde )(?<!\bna )(?<!\bno )(?<!\bem )(?<!\bpara )(?<!\bo )(?<!\ba )(?<!\bos )(?<!\bas )\b([A-Z][A-Za-z]{2,})\s+(SQL|DB|API|SDK|UI|UX|IO|AI|ML|LLM|RAG|JWT|HTTP|HTTPS|REST|RPC)\b"),
        r"\1\2",
    ),
    # Aqua Guard Pro -> AquaGuard Pro, Motion Eye AI -> MotionEye AI.
    # Só junta quando há forte sinal de nome técnico/produto: sufixo Pro/AI/DB/API/etc ou versão.
    (
        "merge_two_title_words_before_technical_suffix",
        re.compile(
            r"(?<!\bda )(?<!\bdo )(?<!\bde )(?<!\bna )(?<!\bno )(?<!\bem )(?<!\bpara )\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})(?=\s+(?:Pro|AI|DB|SQL|API|SDK|v\d+\b|V\d+\b))"
        ),
        r"\1\2",
    ),
    # Legal Engine -> LegalEngine apenas quando colado a linguagem técnica comum de componente/módulo.
    (
        "merge_title_word_engine_in_technical_context",
        re.compile(r"(?<!\bda )(?<!\bdo )(?<!\bde )(?<!\bna )(?<!\bno )(?<!\bem )(?<!\bpara )\b([A-Z][A-Za-z]{2,})\s+(Engine)\b"),
        r"\1\2",
    ),
]


@dataclass(frozen=True)
class CleanupOptions:
    cleanup_table_headers: bool = True
    cleanup_table_text_cells: bool = True
    cleanup_table_numeric_cells: bool = False
    preserve_pipe_count: bool = True
    protect_technical_lines: bool = True
    repair_generic_technical_splits: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_base(text: str, *, stats: dict) -> str:
    out = unicodedata.normalize("NFKC", html.unescape(text))
    for name, pattern, repl in BASE_RULES:
        out, n = pattern.subn(repl, out)
        if n:
            stats["rules_applied"][name] += n
            stats["total_replacements"] += n
    return out


def _apply_rules(text: str, rules: Iterable[Rule], *, stats: dict) -> str:
    out = _normalize_base(text, stats=stats)
    for name, pattern, repl in rules:
        out, n = pattern.subn(repl, out)
        if n:
            stats["rules_applied"][name] += n
            stats["total_replacements"] += n
    return out


def _apply_technical_repairs(text: str, *, stats: dict) -> str:
    out = text
    for name, pattern, repl in TECH_REPAIR_RULES:
        out, n = pattern.subn(repl, out)
        if n:
            stats["rules_applied"][name] += n
            stats["total_replacements"] += n
            stats["technical_split_repairs"] += n
    return out


def _is_table_line(line: str) -> bool:
    return bool(TABLE_LINE_RE.match(line))


def _is_table_separator(line: str) -> bool:
    return bool(TABLE_SEPARATOR_RE.match(line))


def _has_technical_signal(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    return bool(
        TECH_SIGNAL_RE.search(s)
        or ISO_TIMESTAMP_RE.search(s)
        or SCOPE_RE.search(s)
        or URL_OR_PATH_RE.search(s)
        or SNAKE_OR_ID_RE.search(s)
        or CAMEL_OR_PASCAL_RE.search(s)
        or ACRONYM_RE.search(s)
        or VERSION_OR_MODEL_RE.search(s)
        or INLINE_CODE_RE.search(s)
        or HTML_ENTITY_RE.search(s)
    )


def _is_technical_or_code_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if STRUCTURAL_CODE_LINE_RE.match(s):
        return True
    if JSON_KEY_RE.match(s):
        return True
    if ASSIGNMENT_RE.match(s):
        return True
    if ENDPOINT_RE.match(s):
        return True
    return _has_technical_signal(s)


def _protect_implicit_code_blocks(lines: list[str]) -> set[int]:
    """Detecta blocos JSON/config soltos, mesmo sem ```.

    Ex.: Payload esperado seguido de linhas `{`, `"key": ...`, `}`.
    A função não tenta validar JSON completo; só evita mexer em linhas estruturais.
    """
    protected: set[int] = set()
    stack = 0
    block_start: int | None = None

    for i, line in enumerate(lines):
        s = line.strip()

        starts_block = bool(
            (s in {"{", "["})
            or (ASSIGNMENT_RE.match(s) and ("{" in s or "[" in s))
            or (JSON_KEY_RE.match(s) and s.endswith(("{", "[")))
        )

        if stack > 0 or starts_block:
            protected.add(i)
            if starts_block and stack == 0:
                block_start = i

            stack += s.count("{") + s.count("[")
            stack -= s.count("}") + s.count("]")
            if stack < 0:
                stack = 0
            if stack == 0:
                block_start = None
            if block_start is not None and i - block_start > 300:
                # trava anti-falso-positivo em documento muito longo
                stack = 0
                block_start = None

    return protected


def _split_pipe_row(line: str) -> tuple[str, list[str], str]:
    left = "|" if line.lstrip().startswith("|") else ""
    right = "|" if line.rstrip().endswith("|") else ""
    core = line.strip()
    if left:
        core = core[1:]
    if right and core.endswith("|"):
        core = core[:-1]
    return left, core.split("|"), right


def _join_pipe_row(left: str, cells: list[str], right: str) -> str:
    return f"{left} " + " | ".join(c.strip() for c in cells) + f" {right}"


def _cell_is_numeric_like(cell: str) -> bool:
    c = cell.strip()
    if not c:
        return True
    # Células puramente numéricas ou quase numéricas não precisam de OCR cleanup.
    if re.fullmatch(r"[\d\s.,/+\-–—°ºª%()<>≤≥=]*", c):
        return True
    return False


def _cleanup_table_line(
    line: str,
    *,
    is_header_row: bool,
    options: CleanupOptions,
    stats: dict,
) -> str:
    if _is_table_separator(line):
        return line.rstrip()

    original_pipe_count = line.count("|")
    left, cells, right = _split_pipe_row(line)
    new_cells: list[str] = []

    for cell in cells:
        raw = cell.strip()
        if not raw:
            new_cells.append(raw)
            continue

        should_clean = False
        if is_header_row and options.cleanup_table_headers:
            should_clean = True
        elif options.cleanup_table_text_cells and not _cell_is_numeric_like(raw):
            should_clean = True
        elif options.cleanup_table_numeric_cells:
            should_clean = True

        if not should_clean:
            new_cells.append(raw)
            continue

        technical = _is_technical_or_code_line(raw)
        rules = TECH_SAFE_RULES if technical else PROSE_RULES
        cleaned = _apply_rules(raw, rules, stats=stats)

        # Reparos técnicos genéricos só quando a célula já tem forte sinal técnico
        # OU contém acrônimo/sufixo típico de tecnologia/produto. Não usa vocabulário do PDF.
        if options.repair_generic_technical_splits and (technical or re.search(r"\b(?:SQL|DB|API|SDK|AI|Pro|v\d+)\b", cleaned)):
            repaired = _apply_technical_repairs(cleaned, stats=stats)
            cleaned = repaired

        new_cells.append(cleaned.strip())

    out = _join_pipe_row(left, new_cells, right)

    if options.preserve_pipe_count and out.count("|") != original_pipe_count:
        stats["table_lines_reverted_pipe_mismatch"] += 1
        return line.rstrip()

    return out.rstrip()


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def cleanup_ocr_text(markdown: str, *, options: CleanupOptions | None = None) -> tuple[str, dict]:
    """Limpeza OCR genérica pós-table_recognize, segura para RAG em lote.

    Objetivo:
    - melhorar ruídos estruturais comuns de OCR/parser;
    - preservar tabelas Markdown;
    - preservar código, JSON, endpoints, timestamps e tokens técnicos;
    - evitar regras por domínio ou por vocabulário de um PDF específico.

    Não faz:
    - correção de acento por dicionário;
    - correção semântica de palavras;
    - remoção de linhas;
    - alterações em blocos de código fenced;
    - alterações em blocos JSON/config soltos;
    - mudanças que alterem quantidade de pipes em tabela.
    """
    options = options or CleanupOptions()
    stats = {
        "input_chars": len(markdown),
        "output_chars": 0,
        "chars_delta": 0,
        "total_replacements": 0,
        "rules_applied": Counter(),
        "technical_split_repairs": 0,
        "table_lines_seen": 0,
        "table_lines_changed": 0,
        "table_lines_reverted_pipe_mismatch": 0,
        "non_table_lines_changed": 0,
        "code_block_lines_skipped": 0,
        "implicit_code_lines_skipped": 0,
        "technical_lines_protected": 0,
    }

    lines = markdown.splitlines()
    implicit_code_lines = _protect_implicit_code_blocks(lines)

    out: list[str] = []
    in_code_block = False
    in_table_block = False
    table_row_index = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()

        if CODE_FENCE_RE.match(stripped):
            in_code_block = not in_code_block
            stats["code_block_lines_skipped"] += 1
            out.append(line.rstrip())
            continue

        if in_code_block:
            stats["code_block_lines_skipped"] += 1
            out.append(line.rstrip())
            continue

        if idx in implicit_code_lines:
            # Só normalização Unicode/HTML/zero-width; não mexe em espaçamento interno.
            stats["implicit_code_lines_skipped"] += 1
            out.append(_normalize_base(line, stats=stats).rstrip())
            continue

        if _is_table_line(line):
            stats["table_lines_seen"] += 1
            if not in_table_block:
                in_table_block = True
                table_row_index = 0
            new_line = _cleanup_table_line(
                line,
                is_header_row=(table_row_index == 0),
                options=options,
                stats=stats,
            )
            if new_line != line.rstrip():
                stats["table_lines_changed"] += 1
            out.append(new_line)
            table_row_index += 1
            continue

        in_table_block = False
        table_row_index = 0

        technical = options.protect_technical_lines and _is_technical_or_code_line(line)
        if technical:
            stats["technical_lines_protected"] += 1
            new_line = _apply_rules(line, TECH_SAFE_RULES, stats=stats)
            if options.repair_generic_technical_splits:
                new_line = _apply_technical_repairs(new_line, stats=stats)
        else:
            new_line = _apply_rules(line, PROSE_RULES, stats=stats)

        if new_line.strip() != line.strip():
            stats["non_table_lines_changed"] += 1
        out.append(new_line.rstrip())

    result = "\n".join(out).strip() + "\n"
    stats["output_chars"] = len(result)
    stats["chars_delta"] = stats["output_chars"] - stats["input_chars"]
    stats["rules_applied"] = dict(stats["rules_applied"])
    return result, stats
