import json, pathlib, pytest
FIX = pathlib.Path(__file__).parent / "fixtures"

@pytest.fixture(scope="session")
def tiny_cmu_path():
    return FIX / "cmudict_tiny.dict"

@pytest.fixture(scope="session")
def tiny_couplets():
    return [json.loads(l) for l in (FIX / "couplets_tiny.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

@pytest.fixture(scope="session")
def memory(tiny_couplets):
    return tiny_couplets[0]
