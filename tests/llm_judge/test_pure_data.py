import ast
from pathlib import Path

def test_candidate_has_expected_function():
    tree=ast.parse(Path('example_candidate.py').read_text())
    assert any(isinstance(n,ast.FunctionDef) and n.name=='judge_instruction' for n in tree.body)
