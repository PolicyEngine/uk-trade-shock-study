"""Every committed result that used the microdata names one and the same build.

A partial rerun is the failure this guards against: the paper reads macros
from many files, and nothing else would show that one of them was computed on
an earlier data release.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = json.loads((ROOT / "tariff_pipeline/data/input_manifest.json").read_text())

#: Files with no simulation of their own: published tables only, or arithmetic
#: on other results files that do carry the stamp.
NO_MICRODATA = {
    "results.json": "published tables",
    "deflated_inputs.json": "differences between stamped second-stage files",
    "e3_constants.json": "copied from stamped scenario files",
}
FILES = sorted(p for p in RESULTS.glob("*.json") if p.name not in NO_MICRODATA)


def stamp(payload: dict) -> dict:
    return payload.get("provenance") or payload.get("meta", {}).get("provenance") or {}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_result_names_the_pinned_build(path):
    found = stamp(json.loads(path.read_text()))
    text = json.dumps(MANIFEST)
    assert found, f"{path.name} records no data build"
    assert found["certified_data_build_id"] in text
    assert found["certified_data_artifact_sha256"] in text


def test_all_results_share_one_model_version():
    versions = {
        (stamp(d).get("policyengine_version"), stamp(d).get("model_version"))
        for d in (json.loads(p.read_text()) for p in FILES)
    }
    assert len(versions) == 1, versions
