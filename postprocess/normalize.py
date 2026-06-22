from __future__ import annotations

import html
import re
import unicodedata



try:
    import ftfy  # type: ignore
except Exception:  # pragma: no cover
    ftfy = None

INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
TRAILING_SPACES_RE = re.compile(r"[ \t]+$", re.MULTILINE)
MULTI_SPACE_RE = re.compile(r"(?<!\n)[ \t]{2,}")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
LIST_ITEM_MARKER_RE = re.compile(r"^\s*(?:[-–—*+•]|\d+[.)]|[IVXLCDM]+\s*[-–—.)])\s+")
TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)

# Caracteres que unicodedata.normalize("NFKC", ...) funde de forma
# semanticamente destrutiva. NFKC é necessário para outras correções (ex.:
# ligaduras OCR "ﬁ" -> "fi"), então não dá para trocar para NFC puro — em
# vez disso protegemos esses caracteres com placeholders da Private Use
# Area antes do NFKC e restauramos depois.
_NFKC_PROTECT_MAP: dict[str, str] = {
    "ª": "\uE000",  # indicador ordinal feminino: NFKC vira "a" ("1ª" -> "1a")
    "º": "\uE001",  # indicador ordinal masculino: NFKC vira "o" ("5º" -> "5o")
    "²": "\uE002",  # superscript two: NFKC vira "2" (quebra R², m², km²...)
    "³": "\uE003",  # superscript three: NFKC vira "3"
}
_NFKC_RESTORE_MAP = {v: k for k, v in _NFKC_PROTECT_MAP.items()}

def _protect_then_nfkc(text: str) -> tuple[str, int]:
    """Aplica NFKC preservando caracteres com perda semântica conhecida.

    Não reimplementar NFKC em outro módulo — importar daqui!
    Retorna (texto_normalizado, quantidade_de_chars_protegidos) para
    auditoria em stats.
    """
    protected_count = 0
    for original, placeholder in _NFKC_PROTECT_MAP.items():
        occurrences = text.count(original)
        if occurrences:
            protected_count += occurrences
            text = text.replace(original, placeholder)

    text = unicodedata.normalize("NFKC", text)

    for placeholder, original in _NFKC_RESTORE_MAP.items():
        text = text.replace(placeholder, original)

    return text, protected_count

# Padrões de ligatura OCR: quando o OCR não reconhece a ligatura
# tipográfica (fi, fl, ff, ffi, ffl), a(s) letra(s) são omitidas.
# Mantido por compatibilidade/auditoria: detecta sem corrigir por regra ampla.
LIGATURE_MISSING_RE = [
    re.compile(r"\b\w*[bcdfghjklmnpqrstvwxyz]{2}(?:rm|rn|rr|lm|nc|nv|nd|ca|co|cu|ce|ci)\w*\b", re.I),
]

KNOWN_LIGATURE_ERRORS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bconrmação\b", re.I), "confirmação"),
    (re.compile(r"\bconfundese\b", re.I), "confunde-se"),
    (re.compile(r"\bespecíca\b", re.I), "específica"),
    (re.compile(r"\bespecíco\b", re.I), "específico"),
    (re.compile(r"\bcientíca\b", re.I), "científica"),
    (re.compile(r"\bcientíco\b", re.I), "científico"),
    (re.compile(r"\bdiculdade\b", re.I), "dificuldade"),
    (re.compile(r"\bsignicativa\b", re.I), "significativa"),
    (re.compile(r"\bsignicativo\b", re.I), "significativo"),
    (re.compile(r"\bclassicação\b", re.I), "classificação"),
    (re.compile(r"\bmodicação\b", re.I), "modificação"),
    (re.compile(r"\bidenticação\b", re.I), "identificação"),
    (re.compile(r"\bplanicação\b", re.I), "planificação"),
    (re.compile(r"\bquanticação\b", re.I), "quantificação"),
    (re.compile(r"\bvericação\b", re.I), "verificação"),
    (re.compile(r"\bjusticativa\b", re.I), "justificativa"),
    (re.compile(r"\bcerticado\b", re.I), "certificado"),
    (re.compile(r"\bnoticação\b", re.I), "notificação"),
    (re.compile(r"\bsueito\b", re.I), "sujeito"),
]


class OCRRule:
    def __init__(self, name: str, pattern: re.Pattern, replacement: str) -> None:
        self.name = name
        self.pattern = pattern
        self.replacement = replacement


# Regras determinísticas e conservadoras, baseadas nos erros reais vistos no PDF
# de malária. Evitam inferência livre e preservam números/doses.
OCR_CORRECTION_RULES: list[OCRRule] = [
    # Separação/normalização de intervalos de dias: "7°a010°dias" -> "7° ao 10° dias".
    OCRRule("fix_duplicated_degree_day", re.compile(r"(\d+°)°\s*dia\b", re.I), r"\1 dia"),
    OCRRule("fix_day_interval_a0", re.compile(r"(\d+°)\s*a0\s*(\d+°)\s*(dia|dias)\b", re.I), r"\1 ao \2 \3"),
    OCRRule("fix_day_interval_ao_missing_space", re.compile(r"(\d+°)\s*ao\s*(\d+°)\s*(dia|dias)\b", re.I), r"\1 ao \2 \3"),
    OCRRule("fix_degree_day_spacing", re.compile(r"(\d+°)\s*(dia|dias)\b", re.I), r"\1 \2"),
    OCRRule("fix_day_interval_ordinal_only", re.compile(r"(\d+°)\s*a0\s*(\d+°)", re.I), r"\1 ao \2"),

    # Erros frequentes PT-BR/OCR no documento.
    OCRRule("pt_nao", re.compile(r"\bn[ǎaā]o\b", re.I), "não"),
    OCRRule("pt_infeccoes", re.compile(r"\binfec(?:g|c)oes\b", re.I), "infecções"),
    OCRRule("pt_criancas", re.compile(r"\bcrian[gc]as\b", re.I), "crianças"),
    OCRRule("pt_preferencia", re.compile(r"\bprefer[eéê]ncia\b|\bpreferncia\b", re.I), "preferência"),
    OCRRule("pt_refeicoes", re.compile(r"\brefei[gc]oes\b", re.I), "refeições"),
    OCRRule("pt_ictericia", re.compile(r"\bictericia\b", re.I), "icterícia"),
    OCRRule("pt_prevencao", re.compile(r"\bprevengao\b|\bprevencao\b", re.I), "prevenção"),
    OCRRule("pt_combinacao", re.compile(r"\bcombinag[aā]o\b|\bcombinacao\b", re.I), "combinação"),
    OCRRule("pt_administracao", re.compile(r"\badministrag[aā]o\b|\badministracao\b", re.I), "administração"),
    OCRRule("pt_administrar_typo", re.compile(r"\badminitrar\b", re.I), "administrar"),
    OCRRule("pt_mistas", re.compile(r"\bmistasa\b", re.I), "mistas"),

    # Erros de palavras grudadas observados no relatório.
    OCRRule("join_peso_para", re.compile(r"\bpeso\s*para\b|\bpesopara\b", re.I), "peso para"),
    OCRRule("typo_sempre", re.compile(r"\bSepre\b", re.I), "Sempre"),
    OCRRule("typo_escolha", re.compile(r"\bescoa\b", re.I), "escolha"),
    OCRRule("typo_dose_sentence", re.compile(r"\bdos\.(?=\s|$)", re.I), "dose."),
    OCRRule("dada_a", re.compile(r"\bdadaa\b", re.I), "dada a"),
    OCRRule("ou_criancas", re.compile(r"\bu\s+crianças\b", re.I), "ou crianças"),
    OCRRule("menores_de_anos", re.compile(r"\bmenores\s+de\s*(\d+)\s*anos\b", re.I), r"menores de \1 anos"),
]


def _case_like(original: str, replacement: str) -> str:
    """Preserva capitalização simples quando a ocorrência é toda maiúscula/capitalizada."""
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _detect_ligature_errors(text: str) -> dict:
    found: list[dict] = []
    for pattern, correction in KNOWN_LIGATURE_ERRORS:
        for match in pattern.finditer(text):
            found.append({
                "original": match.group(0),
                "suggested": correction,
                "position": match.start(),
            })
    return {
        "ligature_errors_found": len(found),
        "ligature_errors": found[:50],
    }


def _collapse_spaces_outside_tables(text: str) -> str:
    parts: list[str] = []
    last_end = 0
    for match in TABLE_BLOCK_RE.finditer(text):
        parts.append(MULTI_SPACE_RE.sub(" ", text[last_end:match.start()]))
        parts.append(match.group(0))
        last_end = match.end()
    parts.append(MULTI_SPACE_RE.sub(" ", text[last_end:]))
    return "".join(parts)


def _apply_ocr_corrections(text: str, *, max_examples: int = 80) -> tuple[str, dict]:
    """Aplica correções OCR determinísticas e retorna estatísticas auditáveis."""
    examples: list[dict] = []
    by_rule: dict[str, int] = {}
    total = 0

    for rule in OCR_CORRECTION_RULES:
        count = 0

        def repl(match: re.Match) -> str:
            nonlocal count, total
            original = match.group(0)
            # Para backrefs, expand precisa ser usado. Para string simples,
            # mantém capitalização básica quando aplicável.
            expanded = match.expand(rule.replacement)
            replacement = expanded if "\\" in rule.replacement else _case_like(original, expanded)
            if original == replacement:
                return replacement
            count += 1
            total += 1
            if len(examples) < max_examples:
                examples.append({
                    "rule": rule.name,
                    "original": original,
                    "replacement": replacement,
                    "position": match.start(),
                })
            return replacement

        text = rule.pattern.sub(repl, text)
        if count:
            by_rule[rule.name] = count

    return text, {
        "ocr_corrections_applied": total,
        "ocr_corrections_by_rule": by_rule,
        "ocr_corrections_examples": examples,
    }


def _merge_ocr_stats(acc: dict, partial: dict) -> None:
    acc["ocr_corrections_applied"] += partial.get("ocr_corrections_applied", 0)
    for k, v in (partial.get("ocr_corrections_by_rule") or {}).items():
        acc["ocr_corrections_by_rule"][k] = acc["ocr_corrections_by_rule"].get(k, 0) + v
    remaining = 80 - len(acc["ocr_corrections_examples"])
    if remaining > 0:
        acc["ocr_corrections_examples"].extend((partial.get("ocr_corrections_examples") or [])[:remaining])


def _apply_ocr_corrections_outside_tables(text: str) -> tuple[str, dict]:
    """Aplica OCR cleanup somente fora de blocos HTML de tabela.

    Motivo: table_recognize usa padrões determinísticos nos headers/células
    HTML brutos do parser. Corrigir `1°,2°e 3°dias` para `1°,2°e 3° dias`
    antes da conversão pode impedir um handler específico de reconhecer a tabela.
    """
    parts: list[str] = []
    last_end = 0
    stats = {
        "ocr_corrections_applied": 0,
        "ocr_corrections_by_rule": {},
        "ocr_corrections_examples": [],
        "ocr_corrections_mode": "outside_tables_only",
    }
    for match in TABLE_BLOCK_RE.finditer(text):
        outside = text[last_end:match.start()]
        fixed, partial = _apply_ocr_corrections(outside)
        _merge_ocr_stats(stats, partial)
        parts.append(fixed)
        parts.append(match.group(0))
        last_end = match.end()
    outside = text[last_end:]
    fixed, partial = _apply_ocr_corrections(outside)
    _merge_ocr_stats(stats, partial)
    parts.append(fixed)
    return "".join(parts), stats


def _compact_list_items(text: str) -> str:
    """Compacta itens de lista consecutivos que estão separados por linhas em branco.
    Transpõe uma lista frouxa (com \n\n) para uma lista densa (com \n).
    """
    blocks = text.split("\n\n")
    out = []
    for block in blocks:
        if not block.strip():
            continue
        is_list = bool(LIST_ITEM_MARKER_RE.match(block))
        if out and is_list and bool(LIST_ITEM_MARKER_RE.match(out[-1])):
            out[-1] = out[-1] + "\n" + block
        else:
            out.append(block)
    return "\n\n".join(out)


from postprocess.pipeline_stage import PipelineStage

def normalize_text(
    input_stage: PipelineStage | str,
    *,
    collapse_inline_spaces: bool = True,
    apply_ocr_corrections: bool = False,
) -> tuple[PipelineStage, dict]:
    """Normaliza Markdown/HTML extraído por parsers.

    Mantém a API anterior: retorna ``(PipelineStage, stats)``.


    Etapas:
    1. ftfy + Unicode NFKC.
    2. Unescape de entidades HTML.
    3. Normalização de quebras/espaços sem colapsar espaços dentro de <table>.
    4. Correções OCR opcionais e auditáveis para PT-BR/domínio malária.

    Por padrão, correções OCR ficam DESLIGADAS para não alterar HTML de tabelas antes do table_recognize nem afetar métricas de retenção. Quando ativadas, são aplicadas apenas fora de blocos <table>...</table>.
    """
    if isinstance(input_stage, PipelineStage):
        assert input_stage.stage == "raw_decoded", f"Expected stage 'raw_decoded', got '{input_stage.stage}'"
        text = input_stage.text
    else:
        text = input_stage

    before = text
    stats = {
        "input_chars": len(text),
        "html_entities_unescaped": 0,
        "invisible_chars_removed": len(INVISIBLE_RE.findall(text)),
        "tabs_replaced": text.count("\t"),
    }


    if ftfy is not None:
        text = ftfy.fix_text(text)

    text, nfkc_protected = _protect_then_nfkc(text)
    stats["nfkc_protected_chars"] = nfkc_protected

    unescaped = html.unescape(text)
    stats["html_entities_unescaped"] = 1 if unescaped != text else 0
    text = unescaped

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", " ")
    text = INVISIBLE_RE.sub("", text)
    text = TRAILING_SPACES_RE.sub("", text)

    # IMPORTANTE: OCR cleanup não deve rodar dentro de <table>...</table>
    # antes do table_recognize. As regras podem alterar headers/intervalos
    # usados por handlers determinísticos de tabela (ex.: Tabela 10/11).
    if apply_ocr_corrections:
        text, ocr_stats = _apply_ocr_corrections_outside_tables(text)
    else:
        ocr_stats = {
            "ocr_corrections_applied": 0,
            "ocr_corrections_by_rule": {},
            "ocr_corrections_examples": [],
            "ocr_corrections_mode": "disabled_safe_default",
        }
    stats.update(ocr_stats)

    if collapse_inline_spaces:
        text = _collapse_spaces_outside_tables(text)

    text = MULTI_BLANK_RE.sub("\n\n", text)
    text = _compact_list_items(text)
    text = text.strip() + "\n"

    ligature_stats = _detect_ligature_errors(text)
    stats["ligature_errors_found"] = ligature_stats["ligature_errors_found"]
    stats["ligature_errors"] = ligature_stats["ligature_errors"]

    stats["output_chars"] = len(text)
    stats["chars_delta"] = len(text) - len(before)
    return PipelineStage(text=text, stage="normalized"), stats
