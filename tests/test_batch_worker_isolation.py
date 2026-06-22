import sys
import os
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from postprocess.postprocess import _safe_process_markdown_worker

def test_safe_process_markdown_worker_catches_exception():
    input_path = Path("fake_path.md")
    parser = "mineru"
    outdir = Path("outdir")
    source_name = "test_source"

    with patch("postprocess.postprocess.process_markdown") as mock_process:
        mock_process.side_effect = ValueError("Test simulated exception")
        
        # This should NOT raise an exception, but return a dict
        result = _safe_process_markdown_worker(
            input_path=input_path,
            parser=parser,
            outdir=outdir,
            source_name=source_name
        )

        assert isinstance(result, dict)
        assert result["status"] == "error"
        assert result["error"] == "Test simulated exception"
        assert result["parser"] == "mineru"
        assert result["source_name"] == "test_source"
        assert "traceback" in result
        assert "aggregate_score" in result
