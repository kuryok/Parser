import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.table_recognize import TableCandidate
from postprocess.domain_patches.malaria import (
    decode_pdf_cipher,
    _try_malaria_table11_mixed_infection,
    _try_malaria_table9_colspan_body,
    _try_malaria_table10_colspan_values,
)

def test_decode_pdf_cipher():
    raw_text = "Texto \x01UÏDOJDB\x01."
    decoded, stats = decode_pdf_cipher(raw_text)
    assert stats["corrupted_blocks_decoded"] > 0
    assert "TÉCNICA" in decoded

def test_malaria_table11():
    candidate = TableCandidate(
        source_type="html",
        raw="esquemapara p. falciparum infecgoes mistasa p. vivax p. falciparum",
        start=0,
        end=100,
        grid=[
            ["1-3 anos (10 kg)", "Artemeter +Lumefantrina", "1 1 1 1", "1 1 1 1", "1 1 1 1", "1 1 1 1"],
            ["12-14 anos (40 kg)", "Mefloquina(Tabela 7)", "1", "1", "1", "1"],
            ["≥15 anos (60 kg)", "Adulto", "2 2 2 2", "2 2 2 2", "2 2 2 2", "2 2 2 2"]
        ],
        row_has_span=[False, False, False]
    )
    res = _try_malaria_table11_mixed_infection(candidate)
    assert res is not None
    assert len(res.rows) == 3
    assert "Infantil" in res.rows[0]
    assert "Adulto" in res.rows[1]
    assert "Adulto" in res.rows[2]

def test_malaria_table9():
    candidate = TableCandidate(
        source_type="html",
        raw="artesunato mefloquina número de comprimidos por dia",
        start=0,
        end=100,
        grid=[
            ["1-5 anos (10 kg)", "ignored", "1", "2", "3"],
            ["12-14 anos (40 kg)", "ignored", "1", "2", "3"]
        ],
        row_has_span=[False, False]
    )
    res = _try_malaria_table9_colspan_body(candidate)
    assert res is not None
    assert len(res.rows) == 2
    assert "Infantil" in res.rows[0]
    assert "Adulto" in res.rows[1]

def test_malaria_table10():
    candidate = TableCandidate(
        source_type="html",
        raw="quinina doxiciclina primaquina 1°,2°e 3°dias",
        start=0,
        end=100,
        grid=[
            ["≥15 anos (60 kg)", "2 3", "2 3", "4", "5"],
            ["12-14 anos (40 kg)", "1 2", "1 2", "1", "1"]
        ],
        row_has_span=[False, False]
    )
    res = _try_malaria_table10_colspan_values(candidate)
    assert res is not None
    assert len(res.rows) == 2
    assert res.rows[0][1] == "2"
    assert res.rows[0][2] == "3"
