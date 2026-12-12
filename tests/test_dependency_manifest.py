from eval import harness


def test_manifest_records_actual_versions_and_duplicate_distributions(monkeypatch):
    class Distribution:
        def __init__(self, name, version):
            self.metadata = {"Name": name}
            self.version = version

    monkeypatch.setattr(harness.importlib.metadata, "distributions", lambda: [
        Distribution("b", "2"), Distribution("a", "1"), Distribution("a", "3")
    ])
    assert harness.dependency_manifest() == [
        {"name": "a", "version": "1"}, {"name": "a", "version": "3"},
        {"name": "b", "version": "2"},
    ]
