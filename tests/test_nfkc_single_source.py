import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.normalize import normalize_text
from postprocess.ocr_cleanup import cleanup_ocr_text
from postprocess.pipeline_stage import PipelineStage

def test_nfkc_preserves_special_chars_in_both_modules():
    text = "1ª dose, R² = 0,98, 10m² e 5º dia com 10m³"
    
    # 1. normalize_text
    norm_stage, norm_stats = normalize_text(text)
    norm_text = norm_stage.text
    assert "1ª dose" in norm_text
    assert "R² =" in norm_text
    assert "10m²" in norm_text
    assert "5º dia" in norm_text
    assert "10m³" in norm_text
    
    # 2. cleanup_ocr_text
    clean_stage, clean_stats = cleanup_ocr_text(PipelineStage(text=text, stage="tables_converted"))
    clean_text = clean_stage.text
    assert "1ª dose" in clean_text
    assert "R² =" in clean_text
    assert "10m²" in clean_text
    assert "5º dia" in clean_text
    assert "10m³" in clean_text
