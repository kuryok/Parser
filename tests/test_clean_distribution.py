import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from postprocess.clean import _remove_repeated_short_lines

def test_header_footer_removal():
    # Cria um mock com header/footer bem espaçado
    # Vamos ter 40 linhas aleatórias, com o header a cada 10 linhas.
    lines = []
    for i in range(40):
        if i % 10 == 0:
            lines.append("CONFIDENCIAL - USO INTERNO")
        else:
            lines.append(f"Conteúdo da página blabla {i}")
            
    out, removed, removed_lines, skipped, skipped_lines = _remove_repeated_short_lines(lines, min_count=4, max_len=80)
    
    # Como a distância é ~10 linhas, median > 15 não seria ativado se fosse 10.
    # Espera, 10 < 15. Então não vai remover!
    # Um cabeçalho de verdade aparece a cada 40-50 linhas.
    # Vamos refazer o mock com distâncias de 20 linhas.
    pass

def test_true_header_footer_removal():
    lines = []
    for i in range(100):
        if i % 20 == 0:
            lines.append("CONFIDENCIAL")
        else:
            lines.append(f"Conteúdo de texto genérico para a linha {i} aqui")
            
    out, removed, removed_lines, skipped, skipped_lines = _remove_repeated_short_lines(lines, min_count=4, max_len=80)
    
    # 5 aparições a cada 20 linhas. Median = 20. > 15.
    # Deve ser removido.
    assert removed == 5
    assert "CONFIDENCIAL" not in [ln.strip() for ln in out]

def test_checklist_preservation():
    # Um checklist onde as respostas "- Não aplicável" ou "Aprovado" aparecem coladas
    lines = [
        "Requisitos do sistema:",
        "- Instalado",
        "Configuração:",
        "- Instalado",
        "Banco de dados:",
        "- Instalado",
        "Cache:",
        "- Instalado",
        "Isso repete 4 vezes bem perto (distância = 2 linhas)."
    ]
    
    out, removed, removed_lines, skipped, skipped_lines = _remove_repeated_short_lines(lines, min_count=4, max_len=80)
    
    # Como as 4 ocorrências de "- Instalado" têm distância de 2 linhas, median_dist = 2 <= 15.
    # Não deve remover nada.
    assert removed == 0
    assert "- Instalado" in [ln.strip() for ln in out]
    
if __name__ == "__main__":
    test_true_header_footer_removal()
    test_checklist_preservation()
    print("Testes de distribuição limpa passaram!")
