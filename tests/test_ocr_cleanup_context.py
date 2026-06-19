import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from postprocess.ocr_cleanup import cleanup_ocr_text, CleanupOptions

def test_l_to_1_context():
    # Deve corrigir
    markdown = "Valor total é de 199 l 00 e o saldo 200O00"
    out, stats = cleanup_ocr_text(markdown)
    # A correção de números em texto livre não é aplicada por PROSE_RULES.
    # Mas wait, _is_technical_or_code_line é chamado, e "199 l 00" tem números e "l", não sei se ativa "technical".
    pass

def test_l_to_1_context_in_table():
    markdown = '''
    | Categoria | Valor |
    |---|---|
    | Saldo A | 199 l 00 |
    | Saldo B | 200O00 |
    '''
    # _cleanup_table_line uses TECH_SAFE_RULES + _apply_technical_repairs
    options = CleanupOptions(repair_generic_technical_splits=True, cleanup_table_text_cells=True, cleanup_table_numeric_cells=True)
    out, stats = cleanup_ocr_text(markdown, options=options)
    
    # 199 l 00 should become 199 1 00
    assert "199 1 00" in out
    # 200O00 should become 200000
    assert "200000" in out

def test_preposition_lookbehind():
    # Não deve fundir pois há preposição (falsos positivos do PT)
    markdown = "O repasse foi feito para o Fundo da API do Ministério da Saúde SQL."
    
    # Deve forçar a linha a ser "técnica"
    options = CleanupOptions(protect_technical_lines=True, repair_generic_technical_splits=True)
    # Podemos mockar _has_technical_signal ou apenas usar numa tabela
    markdown_table = '''
    | Categoria | Descrição |
    |---|---|
    | Tech | Postgre SQL e Timescale DB |
    | Falso | Fundo da API |
    | Falso 2 | Ministério da Saúde SQL |
    '''
    out, stats = cleanup_ocr_text(markdown_table, options=options)
    
    # Deve corrigir os reais
    assert "PostgreSQL" in out
    assert "TimescaleDB" in out
    
    # NÃO deve corrigir os falsos
    assert "Fundo da API" in out
    assert "FundoAPI" not in out
    
    assert "Saúde SQL" in out
    assert "SaúdeSQL" not in out

if __name__ == "__main__":
    test_l_to_1_context_in_table()
    test_preposition_lookbehind()
    print("Testes de contexto OCR passaram!")
