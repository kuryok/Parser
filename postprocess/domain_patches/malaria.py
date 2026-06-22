import re
from typing import Optional
from postprocess.table_recognize import TableCandidate, RecognizedTable, _is_numeric_cell, render_table_markdown_raw, render_table_json_raw, validate_table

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



# Dicionário reverso para a fonte CMap corrompida (ex: doencas.pdf)
# Decodifica letras maiúsculas e símbolos específicos que foram deslocados
PDF_CIPHER_MAP = {
    # Letras A-Z (maioria deslocada em +1, mapeamos X -> X-1)
    'B': 'A', 'C': 'B', 'D': 'C', 'E': 'D', 'F': 'E', 'G': 'F', 'H': 'G',
    'I': 'H', 'J': 'I', 'K': 'J', 'L': 'K', 'M': 'L', 'N': 'M', 'O': 'N',
    'P': 'O', 'Q': 'P', 'R': 'Q', 'S': 'R', 'T': 'S', 'U': 'T', 'V': 'U',
    'W': 'V', 'X': 'W', 'Y': 'X', 'Z': 'Y', '[': 'Z',
    
    # Acentos e caracteres especiais deslocados
    'Ï': 'É',
    'Ø': 'Ó',
    'Î': 'Ç',
    'Í': 'Ã',
    'È': 'Á',
    'Ð': 'Ê',
    'Þ': 'Ú', # \xc3\x9e -> Ú
    
    # Ligaturas
    'Ę': 'FL', # \xc4\x98 -> FL
    'ĕ': 'FI', # \xc4\x95 -> FI
    
    # Símbolos que substituíram letras maiúsculas ou números
    '"': 'A',
    '$': 'C',
    '&': 'E',
    "'": 'F',
    '-': 'L',
    '/': 'N',
    '0': 'O',
    '1': 'P',
    '4': 'S',
    '.': 'M',
    't': '-', # bullet points list
    '*': 'I',
    '%': 'D',
    'X': 'D',
    '5': 'T',
    '(': 'G',
}

# Palavras completas que são exceções bizarras
WORD_EXCEPTIONS = {
    '0.4': 'OMS',
    '(BCJOFUF': 'GABINETE',
    '\\*OTUJUVJS': 'INSTITUIR',
    '\\*NSTITUIR': 'INSTITUIR',
    '\\*OGMVFO[B': 'INFLUENZA',
    '\\*OWFTUJNFOUP': 'INVESTIMENTO',
    '\\*NVFTUJNFOUP': 'INVESTIMENTO',
    '\\*NVESTIMENTO': 'INVESTIMENTO',
    '35\x0e1\\$3 ': 'RT-PCR ',
    '35\x0e1\\$3': 'RT-PCR',
    '35PC3': 'RT-PCR',
    'DPNQMJcação': 'COMPLICAÇÃO',
}

def decode_pdf_cipher(text: str) -> tuple[str, dict]:
    """
    Detecta e corrige blocos de texto cifrados por falha de CMap no doencas.pdf.
    A falha é caracterizada por palavras totalmente cifradas separadas pelo 
    caractere de controle SOH (\\x01).
    """
    stats = {"corrupted_blocks_decoded": 0}
    
    # Assinatura: presença do SOH e alguma palavra chave corrompida do arquivo
    # UÏDOJDB = TÉCNICA, EJBHOØTUJDP = DIAGNÓSTICO, QSPDFTTBNFOUP = PROCESSAMENTO
    if '\x01' not in text or not any(sig in text for sig in ['UÏDOJDB', 'EJBHOØTUJDP', 'QSPDFTTBNFOUP']):
        return text, stats
        
    out_lines = []
    
    for line in text.splitlines():
        if '\x01' in line:
            line = line.replace('\\$', '$')
            # Split exactly by the SOH character to isolate the ciphered blocks
            parts = line.split('\x01')
            decoded_parts = []
            
            for i, part in enumerate(parts):
                # Extrai os espaços à esquerda para não perder na separação
                left_spaces = len(part) - len(part.lstrip(' '))
                prefix = ' ' * left_spaces
                word_part = part.lstrip(' ')
                
                if i == len(parts) - 1:
                    subparts = word_part.split(' ', 1)
                    word = subparts[0]
                else:
                    word = word_part

                if word in WORD_EXCEPTIONS:
                    decoded_word = WORD_EXCEPTIONS[word]
                elif word == 't':
                    decoded_word = '-'
                else:
                    is_ciphered = False
                    if any(c in word for c in ['Ï', 'Ø', 'Î', 'Í', 'È', 'Ð', 'Þ', 'Ę', 'ĕ']):
                        is_ciphered = True
                    elif word.isupper() or all(c in PDF_CIPHER_MAP or c in "()" for c in word):
                        is_ciphered = True
                    
                    if word in ['(', ')']:
                        is_ciphered = False
                        
                    if is_ciphered:
                        decoded_word = "".join(PDF_CIPHER_MAP.get(c, c) for c in word)
                    else:
                        decoded_word = word

                if i == len(parts) - 1:
                    if len(subparts) > 1:
                        decoded_parts.append(prefix + decoded_word + " " + subparts[1])
                    else:
                        decoded_parts.append(prefix + decoded_word)
                else:
                    decoded_parts.append(prefix + decoded_word)
                    
            out_lines.append(" ".join(decoded_parts))
            stats["corrupted_blocks_decoded"] += 1
        else:
            out_lines.append(line)
            
    return "\n".join(out_lines), stats

from postprocess.normalize import OCRRule
MALARIA_OCR_RULES = [
    OCRRule("pt_malaria", re.compile(r"\bMalaria\b"), "Malária"),
    OCRRule("doxiciclina_nao", re.compile(r"\bDoxiciclinano\b", re.I), "Doxiciclina não"),
    OCRRule("esquema_para", re.compile(r"\bEsquemapara\b", re.I), "Esquema para"),
    OCRRule("falciparum_hyphen", re.compile(r"\bfalci\s*-\s*parum\b", re.I), "falciparum"),
    OCRRule("artemeter_lumefantrina_space", re.compile(r"Artemeter\s*\+\s*Lumefantrina", re.I), "Artemeter + Lumefantrina"),
    OCRRule("mefloquina_space", re.compile(r"Mefloquina\s*\(Tabela", re.I), "Mefloquina (Tabela"),
    OCRRule("tabela_ou_spacing", re.compile(r"\)\s*ou\s*Artesunato", re.I), ") ou Artesunato"),
]
