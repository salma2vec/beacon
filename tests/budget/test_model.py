import pytest
from cegraph.budget.model import Source, Span, Candidate, Allocation


def instance():
    return Allocation((Source("a.py", "def x():\n    return 1\n"),),
                      (Candidate("x", (Span("a.py", 1, 2),), frozenset({"return"})),),
                      (("return", 2),), 100)


def test_roundtrip_canonical_identity_and_source_binding():
    a = instance()
    assert Allocation.from_dict(a.to_dict()) == a
    changed = a.to_dict()
    changed["sources"][0]["text"] = "def x():\n    return 2\n"
    assert Allocation.from_dict(changed).fingerprint != a.fingerprint
    assert a.sources[0].sha256 != Allocation.from_dict(changed).sources[0].sha256


@pytest.mark.parametrize("path", ["../x.py", "/x.py", "x/../y.py", "a\\b.py", "a\nb.py"])
def test_invalid_paths(path):
    with pytest.raises(ValueError):
        Source(path, "pass")


@pytest.mark.parametrize("mutate", [
    lambda x: x.update(budget=True),
    lambda x: x["candidates"][0]["spans"][0].update(end=3),
    lambda x: x["candidates"][0].update(features=["unknown"]),
    lambda x: x.update(weights={"return": -1}),
    lambda x: x.update(candidates=x["candidates"]*2),
])
def test_invalid_instances(mutate):
    obj = instance().to_dict()
    mutate(obj)
    with pytest.raises(ValueError):
        Allocation.from_dict(obj)
