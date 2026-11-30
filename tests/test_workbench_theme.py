import hashlib
import json
import re

import pytest

from bxjudge import workbench_restyle as wr
from bxjudge import workbench_theme as wt


def test_reid_page_keeps_script_contract_and_escapes_embedded_json():
    manifest = {"schema": "s", "cases": [{"case_id": "a", "video": "</script><b>x"}]}
    page = wt.render_reid_page(manifest, "f" * 64)
    for element in wt.REID_IDS:
        assert f'id="{element}"' in page
    assert '<script type="module" src="reid_review.js"></script>' in page
    assert 'href="reid_review.css"' in page and "/_theme/bx_theme.css" in page
    data = re.search(
        r'<script id="data" type="application/json">(.*?)</script>', page, re.DOTALL
    )[1]
    assert "</script>" not in data
    assert json.loads(data) == {"manifest": manifest, "sha": "f" * 64}


def test_inject_shell_is_idempotent_and_preserves_page_scripts():
    original = '<html><style>b{}</style><script>localStorage.getItem("k")</script>'
    once = wt.inject_shell(original, "逐格", "identity-audit")
    twice = wt.inject_shell(once, "逐格", "identity-audit")
    assert once == twice and once.count("<!--bx-shell-->") == 1
    assert '<script>localStorage.getItem("k")</script>' in once
    assert "aria-current=page>逐格核對" in once
    with_body = wt.inject_shell("<html><body class='x'><p>hi</p>", "t", "")
    assert with_body.index("<!--bx-shell-->") > with_body.index("<body")
    with pytest.raises(ValueError):
        wt.inject_shell("<p>nothing</p>", "t", "")


def test_hub_shows_judge_counts_and_escapes_values():
    snapshot = {
        "speed_gate": "PASS",
        "speed_ratio": 0.9,
        "human_reviewed_rows_in_previous_results": 3,
        "side_assignment": {"correct": 1, "wrong": 0, "unknown": 2},
        "core_commit": "abc",
        "rounds": [
            {
                "video": "<v>.mp4",
                "round": 1,
                "ai_outcome": "x",
                "ai_needs_review": True,
                "human_reviewed_in_previous_results": False,
                "human_outcome_recorded": "y",
            }
        ],
    }
    judge = {
        "run": "/r",
        "round_count": 4,
        "review_count": 3,
        "top_reasons": [["identity_unanchored", 3, "identity"]],
        "stores": {"reid-review": 2},
    }
    page = wt.render_hub(snapshot, judge, previous_hub="index.before-v2.html")
    assert "3／4 待覆核" in page and "&lt;v&gt;.mp4" in page and "<v>.mp4" not in page
    assert 'href="/index.before-v2.html"' in page and 'data-bx-workbench="1"' in page
    assert "尚未產生回合裁判資料" in wt.render_hub(snapshot, None)


def make_site(tmp_path):
    site = tmp_path / "site"
    for name in wr.REID_PAGES:
        folder = site / name
        folder.mkdir(parents=True)
        raw = json.dumps({"schema": "s", "cases": []}).encode()
        (folder / "manifest.json").write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        (folder / "index.html").write_text(
            f'<html><script id="data">{{"manifest": {{}}, "sha": "{digest}"}}</script>'
        )
    (site / "_workbench").mkdir()
    (site / "_workbench/snapshot.json").write_text(
        json.dumps({"speed_gate": "PASS", "speed_ratio": 1.0})
    )
    (site / "index.html").write_text("<html>old hub")
    (site / "identity-audit").mkdir()
    (site / "identity-audit/index.html").write_text(
        "<html><style></style><script>x()</script>"
    )
    run = tmp_path / "run"
    (run / "trajectories").mkdir(parents=True)
    (run / "rounds.json").write_text(
        json.dumps(
            [
                {
                    "video": "v.mp4",
                    "round": 1,
                    "needs_review": True,
                    "review_reasons": ["identity_unanchored"],
                    "confidence": 0.0,
                    "geometry_evidence": None,
                    "calibration_id": None,
                }
            ]
        )
    )
    return site, run


def test_restyle_installs_pages_with_one_time_backups(tmp_path):
    site, run = make_site(tmp_path)
    out = wr.restyle(site, run, {}, 0.7)
    assert out["reid_pages"] == list(wr.REID_PAGES) and out["review"] == 1
    assert (site / "index.before-v2.html").read_text() == "<html>old hub"
    assert "工作台總覽" in (site / "index.html").read_text()
    assert (site / "judge/index.json").is_file() and (
        site / "judge/data/v_r1.json"
    ).is_file()
    assert (site / "_theme/bx_theme.css").is_file()
    assert "<script>x()</script>" in (site / "identity-audit/index.html").read_text()
    wr.restyle(site, run, {}, 0.7)
    assert (site / "index.before-v2.html").read_text() == "<html>old hub"
    assert (
        (site / "reid-review/index.before-v2.html")
        .read_text()
        .startswith("<html><script")
    )


def test_restyle_refuses_mismatched_manifest_and_foreign_judge_dir(tmp_path):
    site, run = make_site(tmp_path)
    (site / "reid-review/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        wr.restyle(site, run, {}, 0.7)
    site2, run2 = make_site(tmp_path / "b")
    (site2 / "judge").mkdir()
    with pytest.raises(ValueError, match="not created"):
        wr.restyle(site2, run2, {}, 0.7)
    with pytest.raises(ValueError, match="separate"):
        wr.restyle(run2 / "x", run2, {}, 0.7)


def test_theme_uses_ourspace_night_festival_palette():
    css = (wr.WEB / "bx_theme.css").read_text(encoding="utf-8")
    for token in (
        "--night:#14213a",
        "--night-2:#1d2f4f",
        "--night-3:#0f1a2e",
        "--paper:#f1e6d2",
        "--shu:#c23a2e",
        "--gold-brand:#d9a441",
        "--gold-text:#e9b95a",
    ):
        assert token in css
    dispatch_html = wt.render_dispatch_page()
    assert 'href="dispatch.css"' in dispatch_html and 'src="dispatch.js"' in dispatch_html
    assert 'aria-current=page>選片推論' in dispatch_html
    ref_svg = wt.stadium_reference_svg(show_badges=True)
    assert "#6ee05a" in ref_svg and ">1<" in ref_svg and ">2<" in ref_svg and ">3<" in ref_svg
    judge_html = wt.render_judge_page()
    assert 'id="video-empty-msg"' in judge_html and 'class="stadium-ref"' in judge_html
    assert 'id="show-ref-mask"' in judge_html


def test_reid_challenge_page_uses_its_own_title_and_nav_highlight():
    manifest = {"schema": "s", "cases": [{"case_id": "c1", "video": "v.mp4"}]}
    review_html = wt.render_reid_page(manifest, "a" * 64, page_key="reid-review")
    challenge_html = wt.render_reid_page(manifest, "b" * 64, page_key="reid-challenge")
    assert 'href="/reid-review/" aria-current=page>斷點核對' in review_html
    assert 'href="/reid-challenge/" aria-current=page>挑戰核對' in challenge_html
    assert "挑戰核對" in challenge_html


def test_theme_includes_legacy_page_unification_and_reid_segmented_buttons():
    css = (wr.WEB / "bx_theme.css").read_text(encoding="utf-8")
    assert ".bx-legacy" in css
    reid_css = (wr.WEB / "reid_review.css").read_text(encoding="utf-8")
    assert ".seg-btn" in reid_css and ".origin-banner" in reid_css
    reid_js = (wr.WEB / "reid_review.js").read_text(encoding="utf-8")
    assert "data-seek" in reid_js and "data-rate" in reid_js and "data-choice" in reid_js
    assert "同片同影格" in reid_js and "同一支短片" in reid_js


def test_judge_and_review_pages_support_2x_and_4x_playback_rates():
    judge_html = wt.render_judge_page()
    assert 'data-rate="2"' in judge_html and 'data-rate="4"' in judge_html
    judge_js = (wr.WEB / "judge_view.js").read_text(encoding="utf-8")
    assert "playbackRate" in judge_js and "bxjudge.playbackRate" in judge_js
    reid_js = (wr.WEB / "reid_review.js").read_text(encoding="utf-8")
    assert 'data-rate="2"' in reid_js and 'data-rate="4"' in reid_js
    fx_js = (wr.WEB / "bx_fx.js").read_text(encoding="utf-8")
    assert "[0.25,0.5,1,2,4]" in fx_js


def test_judge_page_has_draggable_timeline_and_light_translucent_overlays():
    judge_html = wt.render_judge_page()
    for token in (
        'id="scrubber"',
        'id="scrubber-span"',
        'id="step-prev"',
        'id="step-next"',
        'id="show-bey-mask"',
    ):
        assert token in judge_html
    judge_js = (wr.WEB / "judge_view.js").read_text(encoding="utf-8")
    assert "$('scrubber')" in judge_js and "stepFrame" in judge_js
    assert "show-bey-mask" in judge_js
    css = (wr.WEB / "bx_theme.css").read_text(encoding="utf-8")
    assert "rgba(240,120,98,.04)" in css and "rgba(111,199,189,.04)" in css
    assert "rgba(110,224,90,.40)" in css


def test_judge_page_separates_blocking_reasons_and_fixes_stop_labels():
    judge_html = wt.render_judge_page()
    assert 'id="reason-notes"' in judge_html and 'id="reason-notes-list"' in judge_html
    judge_js = (wr.WEB / "judge_view.js").read_text(encoding="utf-8")
    assert "停轉判定矛盾" not in judge_js
    assert "慢速反轉停轉" in judge_js and "靜止停轉" in judge_js
    assert "blocking_reasons" in judge_js and "info_reasons" in judge_js
    assert "復活" in judge_js
    css = (wr.WEB / "bx_theme.css").read_text(encoding="utf-8")
    assert ".reason-notes" in css and ".checklist li.note" in css



