import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from postprocess.quality import _compute_content_fidelity

def test_fidelity_exact_match():
    raw = "Esta é uma sentença muito longa para garantir que ela passe pelo filtro de tamanho minimo de 24 caracteres. Aqui está outra sentença igualmente enorme e descritiva."
    clean = "Esta é uma sentença muito longa para garantir que ela passe pelo filtro de tamanho minimo de 24 caracteres. Aqui está outra sentença igualmente enorme e descritiva."
    res = _compute_content_fidelity(raw, clean)
    assert res["sentence_preservation"] == 1.0
    assert res["fuzzy_preserved_sentences"] == 0
    assert not res["fuzzy_extrapolated"]

def test_fidelity_fuzzy_no_sampling():
    raw = "Esta é a primeira sentença que tem ruídos de ocrrr. E a segunda tmb."
    # Tem correções de ocr: "ocrrr" -> "ocr", "tmb" -> "tambem" (se mantiver mais de 86%)
    # "Esta e a primeira sentenca que tem ruidos de ocrrr" -> len=50. "ocr" -> len=48. 48/50 = 0.96.
    clean = "Esta é a primeira sentença que tem ruídos de ocr. E a segunda tambem."
    res = _compute_content_fidelity(raw, clean)
    
    assert res["fuzzy_preserved_sentences"] > 0
    assert res["sentence_preservation"] > 0.5
    assert not res["fuzzy_extrapolated"]

def test_fidelity_fuzzy_with_sampling():
    # Cria milhares de sentenças para estourar o limite.
    # O limite é max_fuzzy_comparisons = 2_500_000
    
    # 5.000 sentenças no raw e no clean (todas com pequeno ruido de ocr no raw)
    base_sentence = "A constituicao federal e o documento mais importante de um pais"
    
    raw_sentences = []
    clean_sentences = []
    
    for i in range(5000):
        # fuzzy matchable
        raw_sentences.append(f"{base_sentence} l {i}")
        clean_sentences.append(f"{base_sentence} 1 {i}")
        
    raw_text = ". ".join(raw_sentences) + "."
    clean_text = ". ".join(clean_sentences) + "."
    
    # max_fuzzy_comparisons = 2_500_000
    # len(clean_canon) = 5000. len(unmatched) = 5000.
    # 5000 * 5000 = 25.000.000 > 2.500.000.
    # Portanto, k = max(1, 2500000 // 5000) = 500.
    # Sample de 500. Extrapola para 5000.
    
    res = _compute_content_fidelity(raw_text, clean_text)
    
    assert res["fuzzy_extrapolated"] is True
    assert res["fuzzy_preserved_sentences"] > 4000
    assert res["sentence_preservation"] > 0.8

if __name__ == "__main__":
    test_fidelity_exact_match()
    test_fidelity_fuzzy_no_sampling()
    test_fidelity_fuzzy_with_sampling()
    print("Testes de fuzzy sampling passaram!")
