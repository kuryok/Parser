import sys
import os
import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.table_recognize import _expand_html_table, _linear_fallback_markdown

def test_bs4_size_limit_protects_against_parser_hang():
    # Cria uma string HTML muito grande (3MB)
    huge_html = "<table>" + ("<tr><td>Data</td></tr>" * 100_000) + "</table>"
    assert len(huge_html) > 2_000_000

    # _expand_html_table deve estourar a exceção de segurança
    with pytest.raises(ValueError, match="Tabela excede limite de segurança do parser \\(2MB\\)"):
        _expand_html_table(huge_html)

    # _linear_fallback_markdown deve retornar None silenciosamente (fallback graceful)
    result = _linear_fallback_markdown(huge_html)
    assert result is None
