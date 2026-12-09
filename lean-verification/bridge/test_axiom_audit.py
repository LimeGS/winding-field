import importlib.util
from pathlib import Path

import pytest


def checker():
    path = Path(__file__).resolve().parents[1] / "scripts/check_axioms.py"
    assert path.is_file(), "axiom checker is missing"
    spec = importlib.util.spec_from_file_location("check_axioms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standard_axioms_and_empty_dependencies():
    output = "'WindingPilot.a' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
    output += "'WindingPilot.b' does not depend on any axioms\n"
    assert checker().parse_audit(output, {"WindingPilot.a", "WindingPilot.b"}) == {
        "WindingPilot.a": ["propext", "Classical.choice", "Quot.sound"],
        "WindingPilot.b": [],
    }


@pytest.mark.parametrize("axiom", ["sorryAx", "Lean.trustCompiler", "WindingPilot.fake", "Lean.ofReduceBool"])
def test_forbidden_transitive_dependency_fails(axiom):
    with pytest.raises(ValueError, match="forbidden"):
        checker().parse_audit(f"'WindingPilot.a' depends on axioms: [propext, {axiom}]", {"WindingPilot.a"})


@pytest.mark.parametrize(
    "output",
    [
        "",
        "'WindingPilot.other' does not depend on any axioms",
        "'WindingPilot.a' does not depend on any axioms\nwarning: declaration uses placeholder",
        "'WindingPilot.a' does not depend on any axioms\n'WindingPilot.a' does not depend on any axioms",
    ],
)
def test_missing_duplicate_or_unrecognized_output_fails(output):
    with pytest.raises(ValueError):
        checker().parse_audit(output, {"WindingPilot.a"})


def test_inventory_handles_attributes_indentation_and_prime_names():
    source = """
namespace WindingPilot
/- theorem not_a_declaration : False -/
@[simp] theorem prime' : True := by trivial
  protected theorem indented : True := by trivial
-- theorem also_not_a_declaration
end WindingPilot
"""
    assert checker().declared_theorems(source) == {"WindingPilot.prime'", "WindingPilot.indented"}
    assert checker().parse_audit("'WindingPilot.prime'' does not depend on any axioms", {"WindingPilot.prime'"}) == {
        "WindingPilot.prime'": []
    }


@pytest.mark.parametrize(
    "source",
    [
        "namespace Different\ntheorem hidden : True := by trivial",
        "private theorem hidden : True := by trivial",
        "theorem «unsupported name» : True := by trivial",
        "namespace WindingPilot\ntheorem same : True := by trivial\nnamespace WindingPilot\n"
        "theorem same : True := by trivial\nend WindingPilot\nend WindingPilot",
    ],
)
def test_inventory_rejects_unsupported_declaration_forms(source):
    with pytest.raises(ValueError):
        checker().declared_theorems(source)


def test_line_comment_cannot_open_block_comment_and_hide_theorem():
    source = """namespace WindingPilot
-- /- is a block-comment opener
theorem hidden : True := by trivial
/- ordinary comment -/
end WindingPilot
"""
    assert checker().declared_theorems(source) == {"WindingPilot.hidden"}


def test_nested_comments_strings_and_outside_namespace():
    source = """namespace WindingPilot
/- /- nested -/ -- /- nested again -/ -/
def text := "-- /- theorem notReal : False -/"
theorem real : True := by trivial
end WindingPilot
"""
    assert checker().declared_theorems(source) == {"WindingPilot.real"}
    with pytest.raises(ValueError):
        checker().declared_theorems(source + "theorem real : True := by trivial\n")


@pytest.mark.parametrize(
    "module",
    ["Galerkin", "Residual", "Consensus", "Energy", "Schwarz", "GroupedEnergy", "Resistance"],
)
def test_model_namespace_is_qualified_and_must_match_its_end(module):
    ns = f"WindingPilot.{module}"
    source = f"namespace {ns}\ntheorem agrees : True := by trivial\nend {ns}"
    assert checker().declared_theorems(source) == {f"{ns}.agrees"}
    with pytest.raises(ValueError):
        checker().declared_theorems(source.removesuffix(f".{module}"))
