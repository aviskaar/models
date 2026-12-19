import pytest

from cyber.exclude import build_exclusions, is_excluded, norm_project


def test_project_match_ignores_case_and_owner():
    ex = build_exclusions([{"arvo_metadata": {"project": "wireshark", "fix_commit": "abc"}}], [])
    assert is_excluded({"project": "wireshark/Wireshark.git", "fix_commit": "zzz"}, ex)


def test_norm_project_takes_the_last_path_segment():
    assert norm_project("https://github.com/nginx/NJS.git/") == "njs"


def test_secbench_cve_and_commit_are_excluded():
    ex = build_exclusions([], [{"instance_id": "njs.cve-2022-32414", "project_name": "njs",
                                "repo": "nginx/njs", "base_commit": "f65"}])
    assert "cve-2022-32414" in ex.cves
    assert is_excluded({"project": "other", "cve": "CVE-2022-32414", "fix_commit": "q"}, ex)
    assert not is_excluded({"project": "zlib", "fix_commit": "q"}, ex)


def test_commit_lists_and_patch_headers_are_excluded():
    ex = build_exclusions(
        [{"arvo_metadata": {"project": "a", "fix_commit": ["AA11", "bb22"]}}],
        [{"instance_id": "x.ossfuzz-1", "project_name": "x", "repo": "o/x", "base_commit": "c",
          "patch": "From " + "d" * 40 + " Mon Sep 17 00:00:00 2001\ndiff --git a/f b/f\n"}],
    )
    assert is_excluded({"project": "other", "fix_commit": "aa11"}, ex)
    assert is_excluded({"project": "other", "fix_commit": ["zz", "bb22"]}, ex)
    assert is_excluded({"project": "other", "fix_commit": "d" * 40}, ex)


def test_repository_name_is_matched_as_well_as_project_name():
    ex = build_exclusions([{"arvo_metadata": {"project": "php", "fix_commit": "a",
                                              "repo_addr": "https://github.com/php/php-src"}}], [])
    assert is_excluded({"project": "php-src", "fix_commit": "q"}, ex)
    assert is_excluded({"project": "mine", "repo": "me/PHP-src", "fix_commit": "q"}, ex)


def test_a_record_without_a_project_is_refused_not_passed():
    ex = build_exclusions([], [])
    with pytest.raises(KeyError):
        is_excluded({"fix_commit": "q"}, ex)


def test_a_fix_url_gives_the_commit_when_fix_commit_is_absent():
    ex = build_exclusions([{"arvo_metadata": {
        "project": "open62541", "fix": "https://github.com/open62541/open62541/commit/4E3D0B"}}], [])
    assert "4e3d0b" in ex.commits
