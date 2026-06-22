import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from postprocess.postprocess import process_markdown

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "regression"
GOLDEN_DIR = FIXTURES_DIR / "goldens"

def pytest_generate_tests(metafunc):
    if "fixture_md" in metafunc.fixturenames:
        input_files = list(FIXTURES_DIR.glob("*.md"))
        metafunc.parametrize("fixture_md", input_files, ids=[p.name for p in input_files])

def test_regression_snapshots(tmp_path, fixture_md):
    """
    Roda process_markdown para cada arquivo .md em tests/fixtures/regression/
    e compara o resultado com os goldens em tests/fixtures/regression/goldens/.
    """
    golden_cleaned = GOLDEN_DIR / f"{fixture_md.stem}.cleaned.md"
    golden_tree = GOLDEN_DIR / f"{fixture_md.stem}.tree.json"
    golden_score = GOLDEN_DIR / f"{fixture_md.stem}.score.json"

    assert golden_cleaned.exists(), f"Golden file ausente: {golden_cleaned}. Rode generate_goldens.py"
    assert golden_tree.exists(), f"Golden file ausente: {golden_tree}"
    assert golden_score.exists(), f"Golden file ausente: {golden_score}"

    result = process_markdown(fixture_md, parser="mineru", outdir=tmp_path)

    current_cleaned = Path(result["cleaned_md"]).read_text(encoding="utf-8")
    current_tree = json.loads(Path(result["tree_json"]).read_text(encoding="utf-8"))
    current_score = json.loads(Path(result["score_json"]).read_text(encoding="utf-8"))

    golden_cleaned_text = golden_cleaned.read_text(encoding="utf-8")
    golden_tree_json = json.loads(golden_tree.read_text(encoding="utf-8"))
    golden_score_json = json.loads(golden_score.read_text(encoding="utf-8"))

    assert current_cleaned == golden_cleaned_text, f"Cleaned Markdown diverge do golden para {fixture_md.name}."
    assert current_tree == golden_tree_json, f"Tree JSON diverge do golden para {fixture_md.name}."
    assert current_score == golden_score_json, f"Score JSON diverge do golden para {fixture_md.name}."
