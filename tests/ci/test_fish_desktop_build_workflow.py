"""Guards for the Fish desktop build workflow (tag-triggered, unsigned zip/AppImage)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "fish-desktop-build.yml"
EXPR = re.compile(r"\$\{\{\s*(github\.|inputs\.|matrix\.|env\.)[^}]*\}\}")


@pytest.fixture(scope="module")
def doc():
    return yaml.safe_load(WORKFLOW.read_text())


def _on(doc):
    return doc.get("on", doc.get(True))


def _run_blocks(doc):
    for job_name, job in doc["jobs"].items():
        for step in job.get("steps", []):
            run = step.get("run")
            if isinstance(run, str):
                yield job_name, step.get("name", ""), run


def test_workflow_triggers_on_a_fish_desktop_tag_and_dispatch(doc):
    on = _on(doc)
    assert isinstance(on, dict)
    assert "fish-desktop-*" in on["push"]["tags"]
    assert "workflow_dispatch" in on


def test_release_creation_is_least_privilege_and_isolated(doc):
    assert doc["permissions"] == {"contents": "read"}
    assert "publish" in doc["jobs"]
    publish = doc["jobs"]["publish"]
    assert publish["permissions"] == {"contents": "write"}
    assert publish["needs"] == "build"
    # build jobs (which run pnpm install/scripts) never get a write token: they either
    # omit ``permissions`` (inheriting the workflow-level contents: read) or set read explicitly.
    build_perm = doc["jobs"]["build"].get("permissions")
    assert build_perm is None or build_perm["contents"] == "read"
    assert doc["permissions"]["contents"] == "read"
    # only the single post-matrix publish job invokes gh release create
    creators = [(j, n) for j, n, r in _run_blocks(doc) if "gh release create" in r]
    assert creators and all(j == "publish" for j, _ in creators)
    assert len(creators) == 1


def test_no_github_expression_is_interpolated_inside_a_run_block(doc):
    offenders = []
    for job_name, step_name, run in _run_blocks(doc):
        found = EXPR.findall(run)
        if found:
            offenders.append((job_name, step_name, found))
    assert offenders == []


def test_tag_and_token_are_passed_via_env_in_the_publish_step(doc):
    publish = doc["jobs"]["publish"]
    step = next(s for s in publish["steps"] if "run" in s)
    assert step["env"]["TAG"] == "${{ github.ref_name }}"
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert '"$TAG"' in step["run"]


def test_signing_disabled_and_every_builder_call_is_publish_never(doc):
    build = doc["jobs"]["build"]
    env = build["env"]
    assert env["CSC_IDENTITY_AUTO_DISCOVERY"] == "false"
    assert env["CSC_LINK"] == ""
    assert env["APPLE_ID"] == ""
    builder_runs = [r for j, n, r in _run_blocks(doc) if "builder" in r]
    assert len(builder_runs) >= 3
    assert all("--publish never" in r for r in builder_runs)
    assert all(r.strip().startswith("pnpm --dir apps/desktop run builder") for r in builder_runs)


def test_matrix_covers_all_three_platforms_with_matching_package_steps(doc):
    oses = {row["os"]: row["platform"] for row in doc["jobs"]["build"]["strategy"]["matrix"]["include"]}
    assert oses == {"windows-latest": "win", "macos-latest": "mac", "ubuntu-24.04": "linux"}
    steps = {s.get("name"): s for s in doc["jobs"]["build"]["steps"]}
    assert "--win zip" in steps["Package Windows zip"]["run"] and steps["Package Windows zip"]["if"] == "matrix.platform == 'win'"
    assert "--mac zip" in steps["Package macOS zip"]["run"] and steps["Package macOS zip"]["if"] == "matrix.platform == 'mac'"
    assert "--linux AppImage" in steps["Package Linux AppImage"]["run"]
    assert steps["Package Linux AppImage"]["if"] == "matrix.platform == 'linux'"
