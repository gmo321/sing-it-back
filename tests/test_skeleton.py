"""Skeleton checks (T-002): every module imports, key constants, fixture consistency."""
import importlib

import pytest

MODULES = [
    "singback.constants",
    "singback.config",
    "singback.utils",
    "singback.package",
    "singback.preprocessing.setup_data",
    "singback.preprocessing.safe_npy",
    "singback.preprocessing.raw",
    "singback.preprocessing.clean",
    "singback.preprocessing.split",
    "singback.preprocessing.keywords",
    "singback.preprocessing.build",
    "singback.preprocessing.load",
    "singback.preprocessing.report",
    "singback.text.cmu",
    "singback.text.syllabify",
    "singback.constraints.spec",
    "singback.constraints.prompts",
    "singback.constraints.llm_prompt",
    "singback.models.loading",
    "singback.models.train_data",
    "singback.models.train",
    "singback.models.generate",
    "singback.models.prompted",
    "singback.decode.token_table",
    "singback.decode.lexicon",
    "singback.decode.state",
    "singback.decode.beam",
    "singback.decode.hf_scorer",
    "singback.decode.run",
    "singback.evaluation.constraint",
    "singback.evaluation.text_metrics",
    "singback.evaluation.ppl",
    "singback.evaluation.evaluate",
    "singback.evaluation.ppl_check",
    "singback.analysis.tables",
    "singback.analysis.bootstrap",
    "singback.analysis.plots",
    "singback.analysis.breakdown",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_constants():
    from singback import constants
    assert constants.SEED == 13
    assert "is" in constants.STOPWORDS
    assert "la" in constants.FILLERS


def test_fixture_couplets_syllables_match_notes(tiny_couplets):
    assert len(tiny_couplets) == 6
    for couplet in tiny_couplets:
        assert len(couplet["lines"]) == 2
        for line in couplet["lines"]:
            assert sum(line["syllables_per_word"]) == len(line["notes"]), couplet["couplet_id"]
