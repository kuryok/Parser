import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.table_recognize import recognize_tables
from postprocess.structure import build_tree

def test_linear_fallback_no_html_leaked():
    bad_html = """
    <table>
      <tr><th>Nome</th><th>Idade</th></tr>
      <tr><td>Ana</td></tr>
      <tr><td colspan="5">Quebrado</td></tr>
    </table>
    """
    out, stats = recognize_tables(bad_html)
    assert "<table" not in out
    assert "<tr" not in out
    assert "<td" not in out
    assert "- Nome: Ana" in out or "- Ana" in out or "Nome | Idade" in out

def test_prose_rendering_and_metadata():
    html = """
    <table>
      <tr>
        <th>Col 1</th><th>Col 2</th><th>Col 3</th><th>Col 4</th><th>Col 5</th><th>Col 6</th><th>Col 7</th>
      </tr>
      <tr>
        <td>Val 1</td><td>Val 2</td><td>Val 3</td><td>Val 4</td><td>Val 5</td><td>Val 6</td><td>Val 7</td>
      </tr>
    </table>
    """
    out, stats = recognize_tables(html)
    tree = build_tree(out, recognized_tables_json=stats.recognized_tables_json)
    
    # Busca o nó da tabela
    table_node = None
    for child in tree["children"]:
        if child["type"] == "table":
            table_node = child
            break
            
    assert table_node is not None
    assert "confidence" in table_node["meta"]
    assert "table_warnings" in table_node["meta"]
    assert "prose_rendering" in table_node["meta"]
    
    prose = table_node["meta"]["prose_rendering"]
    assert "Col 1: Val 1" in prose
    assert "Col 7: Val 7" in prose

