import json
import shutil
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from postprocess.postprocess import process_markdown

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "regression"
GOLDEN_DIR = FIXTURES_DIR / "goldens"

def generate_all_goldens():
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    
    for input_md in FIXTURES_DIR.glob("*.md"):
        print(f"Gerando goldens para {input_md.name}...")
        
        result = process_markdown(input_md, parser="mineru", outdir=GOLDEN_DIR)
        src_dir = Path(result["outdir"])
        
        for suffix in [".cleaned.md", ".tree.json", ".score.json"]:
            src_file = src_dir / f"{input_md.stem}{suffix}"
            dst_file = GOLDEN_DIR / f"{input_md.stem}{suffix}"
            if src_file.exists():
                shutil.copy2(src_file, dst_file)
        
        shutil.rmtree(GOLDEN_DIR / "mineru", ignore_errors=True)
        print(f"Concluído para {input_md.name}.")

if __name__ == "__main__":
    generate_all_goldens()
