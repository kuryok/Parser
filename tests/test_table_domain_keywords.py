import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from postprocess.table_recognize import recognize_tables, _row_is_internal_subheader, _looks_like_header_continuation_row

def test_fallback_when_no_keywords():
    header = ["Idade", "Dose"]
    row = ["Idade", "Dose"]
    
    assert _row_is_internal_subheader(header, row) is True
    assert _row_is_internal_subheader(header, row, domain_keywords=set()) is True

def test_domain_keywords_injection():
    custom_keywords = {"tributo", "imposto", "aliquota", "base de calculo"}
    header = ["Categoria", "Alíquota"]
    row = ["Categoria", "Tributo Retido"]
    
    assert _row_is_internal_subheader(header, row, domain_keywords=set()) is False
    assert _row_is_internal_subheader(header, row, domain_keywords=custom_keywords) is True

def test_pipeline_integration():
    html = '''
    <table>
        <tr><th>Categoria</th><th>Valor</th><th>Alíquota</th></tr>
        <tr><td>Fisica</td><td>100</td><td>5%</td></tr>
        <tr><td>Categoria</td><td>Tributo</td><td>Alíquota</td></tr>
        <tr><td>Juridica</td><td>200</td><td>10%</td></tr>
    </table>
    '''
    
    custom_keywords = {"tributo", "aliquota", "imposto"}
    out_custom, stats_custom = recognize_tables(html, domain_keywords=custom_keywords)
    
    assert "Tributo" not in out_custom
    assert stats_custom.repeated_header_rows_removed > 0
    
    html_malaria = '''
    <table>
        <tr><th>Idade/peso</th><th>Dose</th><th>Dias</th></tr>
        <tr><td>1-5 anos</td><td>1</td><td>3</td></tr>
        <tr><td>Idade/peso</td><td>Cloroquina</td><td>Primaquina</td></tr>
        <tr><td>6-10 anos</td><td>2</td><td>5</td></tr>
    </table>
    '''
    out_def, stats_def = recognize_tables(html_malaria)
    assert "Cloroquina" not in out_def
    assert stats_def.repeated_header_rows_removed > 0
    
    print("Todos os testes passaram com sucesso!")

if __name__ == "__main__":
    test_fallback_when_no_keywords()
    test_domain_keywords_injection()
    test_pipeline_integration()
