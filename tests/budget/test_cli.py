import json
import pytest
from cegraph.budget.cli import main


def test_cli_retrieval_and_independent_check_ignore_claimed_verification(tmp_path):
    repo = tmp_path/"repo"
    repo.mkdir()
    (repo/"a.py").write_text("def counter(value):\n    return value+1\n")
    artifact = tmp_path/"result.json"
    check = tmp_path/"check.json"
    assert main(["retrieve", str(repo), "counter value", "--budget", "100", "--output", str(artifact)]) == 0
    report = json.loads(artifact.read_text())
    report["verification"] = {"valid": False, "status": "invented"}
    artifact.write_text(json.dumps(report))
    assert main(["verify", str(artifact), "--output", str(check)]) == 0
    assert json.loads(check.read_text())["valid"]
    report["certificate"]["context"]["tokens"] = 0
    artifact.write_text(json.dumps(report))
    assert main(["verify", str(artifact), "--output", str(check)]) == 1


def test_cli_duplicate_json_and_packaged_benchmark(tmp_path):
    artifact = tmp_path/"report.json"
    artifact.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(SystemExit):
        main(["solve", str(artifact)])
    assert main(["benchmark", "--budgets", "96", "--max-candidates", "3", "--output", str(artifact)]) == 0
    assert main(["replay", str(artifact), "--output", str(tmp_path/"check.json")]) == 0
