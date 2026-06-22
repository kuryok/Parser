import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.pipeline_stage import PipelineStage
from postprocess.ocr_cleanup import cleanup_ocr_text

def test_pipeline_order_enforced():
    # Estágio errado
    stage = PipelineStage(text="Texto", stage="normalized")
    
    with pytest.raises(AssertionError, match="Expected stage 'tables_converted', got 'normalized'"):
        cleanup_ocr_text(stage)
