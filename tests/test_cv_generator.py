import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda

from assistant import cli, cv_generator
from assistant.cv_generator import CV, PageSettings, escape_latex, load_cv, to_latex
from assistant.cv_provenance import source_cv_provenance
from assistant.cv_tailoring import TailoringReport


def _portable_cv() -> dict:
    return {
        "schema_version": 1,
        "name": "Example",
        "title": "AI Engineer",
        "email": "example@example.com",
        "phone": "",
        "location": "Budapest",
        "links": [],
        "summary": "First paragraph.\n\nSecond paragraph.",
        "skills": ["Python"],
        "experience": [
            {
                "company": "Example Co",
                "role": "Engineer",
                "dates": "2024 - Present",
                "bullets": ["Built Python services."],
            }
        ],
        "education": [],
        "publications": [],
        "certifications": [],
        "languages": [{"name": "English", "proficiency": "Fluent"}],
    }


@pytest.fixture(autouse=True)
def fake_model_identity(monkeypatch):
    monkeypatch.setattr(cv_generator, "local_model_identity", lambda llm, **kwargs: "fake-v1")


def test_latex_preserves_sections_and_escapes_text():
    cv = CV(
        name="Example & Co",
        skills=["C++", "Python"],
        experience=[
            {
                "company": "Company",
                "role": "Engineer",
                "dates": "2024",
                "bullets": ["Improved performance by 10%."],
            }
        ],
        education=[{"institution": "University", "degree": "BSc"}],
        publications=[{"title": "Paper"}],
        certifications=[{"name": "Certificate"}],
        languages=[
            {"name": "English", "proficiency": "Native"},
            {"name": "Hungarian", "proficiency": "Native"},
            {"name": "German", "proficiency": "Basic"},
        ],
    )
    latex = to_latex(cv)
    assert r"\documentclass[12pt,a4paper]{article}" in latex
    assert r"Example \& Co" in latex
    assert r"10\%" in latex
    for title in (
        "Skills",
        "Experience",
        "Languages",
        "Education",
        "Publications",
        "Certifications",
    ):
        assert rf"\section*{{{title}}}" in latex
    assert "English: Native, Hungarian: Native, German: Basic" in latex
    assert escape_latex("_#$") == r"\_\#\$"


def test_languages_are_optional_for_existing_source_cvs():
    cv = CV(name="Example")
    assert cv.languages == []
    assert r"\section*{Languages}" not in to_latex(cv)


def test_load_cv_accepts_versioned_portable_contract(tmp_path):
    source = tmp_path / "cv.json"
    source.write_text(json.dumps(_portable_cv()), encoding="utf-8")

    cv = load_cv(source)

    assert cv.name == "Example"
    assert cv.summary == "First paragraph.\n\nSecond paragraph."
    assert cv.experience[0].bullets == ["Built Python services."]


def test_load_cv_ignores_website_copy_and_never_promotes_it_to_evidence(tmp_path):
    data = _portable_cv()
    del data["schema_version"]
    data["summary"] = ["First paragraph.", "Second paragraph."]
    data["experience"][0]["highlights"] = ["A legacy highlight."]
    data["website"] = {"ai_engineering": ["Website-only claim that must not become a role bullet."]}
    source = tmp_path / "legacy-cv.json"
    source.write_text(json.dumps(data), encoding="utf-8")

    cv = load_cv(source)

    assert cv.summary == "First paragraph. Second paragraph."
    assert cv.experience[0].bullets == ["Built Python services."]
    assert all("Website-only claim" not in bullet for bullet in cv.experience[0].bullets)


def test_load_cv_rejects_unsupported_schema_version(tmp_path):
    data = _portable_cv() | {"schema_version": 2}
    source = tmp_path / "cv.json"
    source.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported CV schema_version"):
        load_cv(source)


def test_source_cv_provenance_matches_canonical_json_hash(tmp_path):
    data = _portable_cv()
    source = tmp_path / "cv.json"
    source.write_text(json.dumps(data, indent=4), encoding="utf-8")
    expected = hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    provenance = source_cv_provenance(source)

    assert provenance == {
        "source_cv_sha256": expected,
        "source_cv_schema_version": 1,
    }


def test_source_cv_provenance_uses_clean_git_reference_and_marks_edits(tmp_path):
    repo = tmp_path / "career-source"
    (repo / "data").mkdir(parents=True)
    source = repo / "data" / "cv.json"
    source.write_text(json.dumps(_portable_cv()), encoding="utf-8")
    for arguments in (
        ["init", "-q"],
        ["config", "user.email", "example@example.com"],
        ["config", "user.name", "Example"],
        ["add", "data/cv.json"],
        ["commit", "-qm", "Add CV"],
    ):
        subprocess.run(["git", "-C", str(repo), *arguments], check=True)

    clean = source_cv_provenance(source)
    assert clean["source_cv_ref"].startswith("career-source@")
    assert clean["source_cv_ref"].endswith(":data/cv.json")
    assert "@worktree" not in clean["source_cv_ref"]

    source.write_text(json.dumps(_portable_cv(), indent=4), encoding="utf-8")
    edited = source_cv_provenance(source)
    assert edited["source_cv_sha256"] == clean["source_cv_sha256"]
    assert edited["source_cv_ref"] == "career-source@worktree:data/cv.json"


def test_ai_native_practice_is_not_part_of_cv_schema_or_rendering():
    assert "ai_native" not in CV.model_fields
    with pytest.raises(ValueError):
        CV.model_validate({"name": "Example", "ai_native": ["Old section"]})
    assert "AI-Native Practice" not in to_latex(CV(name="Example"))


def test_latex_uses_custom_page_settings_without_changing_cv():
    cv = CV(name="Example")
    latex = to_latex(cv, page_settings=PageSettings("letter", 11, 2.5))
    assert r"\documentclass[11pt,letterpaper]{article}" in latex
    assert r"\usepackage[margin=2.5cm]{geometry}" in latex
    assert r"\documentclass[12pt,a4paper]{article}" in to_latex(cv)


def test_cli_applies_page_settings_to_pdf(tmp_path, monkeypatch):
    from assistant import cv_tailoring, generic_cv

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    output = tmp_path / "cv.pdf"
    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(
        cv_tailoring,
        "polish_with_report",
        lambda cv, llm, **kwargs: (cv, TailoringReport()),
    )
    monkeypatch.setattr(generic_cv, "write_pdf", lambda latex, path: path.write_text(latex))
    monkeypatch.setattr(generic_cv, "pdf_page_count", lambda path: 1)
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--output",
            str(output),
            "--paper-size",
            "letter",
            "--font-size",
            "12",
            "--margin-cm",
            "2.5",
        ]
    )
    assert r"\documentclass[12pt,letterpaper]{article}" in output.read_text()
    assert r"\usepackage[margin=2.5cm]{geometry}" in output.read_text()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--paper-size", "tabloid"),
        ("--font-size", "13"),
        ("--margin-cm", "0"),
        ("--margin-cm", "5.1"),
        ("--margin-cm", "nan"),
        ("--margin-cm", "inf"),
        ("--margin-cm", r"1cm,includehead"),
    ],
)
def test_cli_rejects_invalid_page_settings(tmp_path, capsys, option, value):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "generate",
                "--cv",
                str(tmp_path / "source.json"),
                "--output",
                str(tmp_path / "cv.pdf"),
                option,
                value,
            ]
        )
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_latex_renders_anonymous_project_bullets_under_employer_heading():
    cv = CV(
        name="Example",
        experience=[
            {
                "company": "EPAM",
                "role": "Engineer",
                "dates": "2023 - 2025",
                "bullets": [
                    "Delivered solutions for multiple clients.",
                    "Developed recommender models over two years.",
                    "Deployed services with Docker.",
                    "Supported production services.",
                    "Built data pipelines during a six-month project.",
                    "Tuned Spark workloads.",
                ],
            }
        ],
    )
    original = cv.model_dump_json()

    latex = to_latex(cv)

    assert r"\textbf{Engineer} -- EPAM" in latex
    assert r"\textit{" not in latex
    assert r"\item Developed recommender models over two years." in latex
    assert r"\item Deployed services with Docker." in latex
    assert r"\item Supported production services." in latex
    assert r"\item Delivered solutions for multiple clients." in latex
    assert latex.count(r"\begin{itemize}") == latex.count(r"\end{itemize}") == 1
    assert cv.model_dump_json() == original


def test_latex_adds_space_between_work_experiences():
    cv = CV(
        name="Example",
        experience=[
            {
                "company": "Current Co",
                "role": "Engineer",
                "dates": "2024 - Present",
                "bullets": ["Built Python pipelines."],
            },
            {
                "company": "Previous Co",
                "role": "Developer",
                "dates": "2022 - 2024",
                "bullets": ["Developed SQL reports."],
            },
        ],
    )

    latex = to_latex(cv)

    assert latex.count(r"\vspace{0.45em}") == len(cv.experience) - 1


def test_cli_writes_separate_report_not_match_score_in_cv(tmp_path, monkeypatch, capsys):
    from assistant import cv_tailoring

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    job = tmp_path / "job.txt"
    job.write_text("Python required")
    output = tmp_path / "cv.pdf"
    report = TailoringReport(
        match_percent=50,
        must_have_percent=50,
        warnings=["A rewrite was rejected."],
        unresolved_eligibility_ids=["requirement/0"],
    )
    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(
        cv_tailoring,
        "tailor_with_report",
        lambda cv, description, llm, **kwargs: (cv, report),
    )
    monkeypatch.setattr(
        cv_generator,
        "write_pdf",
        lambda latex, path: path.write_text(latex),
    )
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--job",
            str(job),
            "--output",
            str(output),
        ]
    )
    assert output.exists()
    exported = json.loads(output.with_suffix(".json").read_text())
    audit = json.loads(output.with_suffix(".report.json").read_text())
    assert "match_percent" not in exported
    assert audit["match_percent"] == 50
    source_data = json.loads(source.read_text(encoding="utf-8"))
    assert (
        audit["source_cv_sha256"]
        == hashlib.sha256(
            json.dumps(
                source_data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )
    assert audit["source_cv_schema_version"] is None
    assert audit["source_cv_ref"] is None
    captured = capsys.readouterr()
    assert "50.0%" in captured.out
    assert "not a hiring probability" in captured.out
    assert "parsed and cached" in captured.out
    assert "rejected" in captured.err
    assert "eligibility" in captured.err


def test_cli_general_cv_also_writes_rewrite_audit(tmp_path, monkeypatch):
    from assistant import cv_tailoring, generic_cv

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    output = tmp_path / "cv.pdf"
    cache_dir = tmp_path / "unused-job-cache"
    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(
        cv_tailoring,
        "polish_with_report",
        lambda cv, llm, **kwargs: (
            cv,
            TailoringReport(label="General-purpose CV rewrite audit"),
        ),
    )
    monkeypatch.setattr(generic_cv, "write_pdf", lambda latex, path: path.write_text(latex))
    monkeypatch.setattr(generic_cv, "pdf_page_count", lambda path: 1)
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--output",
            str(output),
            "--job-cache",
            str(cache_dir),
        ]
    )
    assert output.with_suffix(".report.json").exists()
    assert not cache_dir.exists()
    assert r"\documentclass[11pt,a4paper]{article}" in output.read_text()


def test_cli_passes_selected_profile_to_selection_and_packing(tmp_path, monkeypatch):
    from assistant import cv_tailoring, generic_cv

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    output = tmp_path / "cv.pdf"
    calls = []

    def polish(cv, llm, *, profile, **kwargs):
        calls.append(("polish", profile))
        return cv, TailoringReport(
            profile_id=profile.id,
            profile_name=profile.name,
            profile_fingerprint=profile.fingerprint(),
        )

    def fit(cv, report, path, settings, *, profile, allow_layout_fallback):
        calls.append(("fit", profile))
        path.write_text("rendered")
        return cv, settings, 1

    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(cv_tailoring, "polish_with_report", polish)
    monkeypatch.setattr(generic_cv, "fit_generic_cv_to_pages", fit)

    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--profile",
            "ml-engineering-pipelines",
            "--output",
            str(output),
        ]
    )

    assert [stage for stage, _ in calls] == ["polish", "fit"]
    assert {profile.id for _, profile in calls} == {"ml-engineering-pipelines"}
    report = json.loads(output.with_suffix(".report.json").read_text())
    assert report["profile_id"] == "ml-engineering-pipelines"
    assert report["profile_name"] == ("Machine Learning Engineer — Classical ML and Pipelines")
    assert report["profile_fingerprint"] == calls[0][1].fingerprint()


def test_cli_profile_requires_generic_mode(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "generate",
                "--cv",
                str(tmp_path / "source.json"),
                "--job",
                str(tmp_path / "job.txt"),
                "--profile",
                "ai-engineering-agentic",
                "--output",
                str(tmp_path / "cv.pdf"),
            ]
        )
    assert exc.value.code == 2
    assert "--profile is only supported without --job" in capsys.readouterr().err


def test_cli_exports_rewritten_experience_for_every_role(tmp_path, monkeypatch):
    from assistant import generic_cv

    cv = CV(
        name="Example",
        summary="I build pipelines.",
        skills=["Python", "SQL"],
        experience=[
            {
                "company": "Current Co",
                "role": "Engineer",
                "dates": "2024",
                "bullets": ["Built Python pipelines.", "Maintained SQL reports."],
            },
            {
                "company": "Previous Co",
                "role": "Developer",
                "dates": "2023",
                "bullets": ["Client A: Supported a prototype."],
            },
        ],
    )
    rewritten = {
        "experience/0/groups/0": ("Developed Python pipelines and updated SQL reports."),
        "experience/1/groups/0": ("Client A: provided support for a prototype."),
    }
    responses = iter(
        [
            {
                "bullets": {
                    sid: {"source_ids": [sid], "text": text} for sid, text in rewritten.items()
                },
                "summary_sentences": [],
            },
            {
                "verdicts": {
                    sid: {
                        "status": "supported",
                        "reason": "Preserves the original facts.",
                    }
                    for sid in rewritten
                }
            },
        ]
    )
    llm = RunnableLambda(lambda prompt, **kwargs: json.dumps(next(responses)))
    source = tmp_path / "source.json"
    source.write_text(cv.model_dump_json())
    output = tmp_path / "cv.pdf"
    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: llm)
    monkeypatch.setattr(generic_cv, "write_pdf", lambda latex, path: path.write_text(latex))
    monkeypatch.setattr(generic_cv, "pdf_page_count", lambda path: 1)
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--output",
            str(output),
        ]
    )

    exported = CV.model_validate_json(output.with_suffix(".json").read_text())
    assert [role.bullets for role in exported.experience] == [
        [rewritten["experience/0/groups/0"]],
        [rewritten["experience/1/groups/0"]],
    ]
    for text in rewritten.values():
        assert text in output.read_text()
    assert exported.model_dump(exclude={"experience"}) == cv.model_dump(exclude={"experience"})
    assert [role.model_dump(exclude={"bullets"}) for role in exported.experience] == [
        role.model_dump(exclude={"bullets"}) for role in cv.experience
    ]
    assert source.read_text() == cv.model_dump_json()
    report = TailoringReport.model_validate_json(output.with_suffix(".report.json").read_text())
    bullet_rewrites = [item for item in report.rewrites if item.target_id != "summary"]
    assert len(bullet_rewrites) == 2
    assert all(
        item.status == "accepted" and item.exported != item.original for item in bullet_rewrites
    )


@pytest.mark.parametrize("refresh", [False, True])
def test_cli_passes_cache_options_and_displays_reuse(tmp_path, monkeypatch, capsys, refresh):
    from assistant import cv_tailoring

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    job = tmp_path / "job.txt"
    job.write_text("Python required")
    output = tmp_path / "cv.pdf"
    cache_dir = tmp_path / "requirements"
    calls = []

    def tailor(cv, description, llm, *, rubric, job_cache, refresh_job_analysis, **kwargs):
        calls.append((description, rubric, job_cache, refresh_job_analysis))
        return cv, TailoringReport(job_analysis_cached=not refresh)

    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(cv_tailoring, "tailor_with_report", tailor)
    monkeypatch.setattr(cv_generator, "write_pdf", lambda latex, path: path.write_text(latex))
    args = [
        "generate",
        "--cv",
        str(source),
        "--job",
        str(job),
        "--output",
        str(output),
        "--job-cache",
        str(cache_dir),
    ]
    if refresh:
        args.append("--refresh-job-analysis")
    cli.main(args)
    assert calls == [("Python required", None, cache_dir, refresh)]
    expected = "parsed and cached" if refresh else "reused cached"
    assert expected in capsys.readouterr().out


def test_cli_default_cache_directory(tmp_path, monkeypatch):
    from assistant import cv_tailoring

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    job = tmp_path / "job.txt"
    job.write_text("Python required")
    output = tmp_path / "cv.pdf"
    calls = []

    def tailor(cv, description, llm, **kwargs):
        calls.append(kwargs)
        return cv, TailoringReport()

    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(cv_tailoring, "tailor_with_report", tailor)
    monkeypatch.setattr(cv_generator, "write_pdf", lambda latex, path: path.write_text(latex))
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--job",
            str(job),
            "--output",
            str(output),
        ]
    )
    assert calls == [
        {
            "rubric": None,
            "job_cache": Path("output/job-requirements"),
            "refresh_job_analysis": False,
            "matching_cache": Path("output/cv-matches"),
            "refresh_matching": False,
            "model_identity": "fake-v1",
            "retries": 0,
        }
    ]


def test_cli_refresh_requires_job_before_loading_cv(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "generate",
                "--cv",
                "missing.json",
                "--output",
                "cv.pdf",
                "--refresh-job-analysis",
            ]
        )
    assert exc.value.code == 2
    assert "--refresh-job-analysis requires --job" in capsys.readouterr().err


@pytest.mark.parametrize("opt_in", [False, True])
def test_tailor_cv_passes_optional_cache_settings(tmp_path, monkeypatch, opt_in):
    from assistant import cv_tailoring

    cv = CV(name="Example")
    llm = object()
    diagnostics = cv_generator.TailorDiagnostics()
    cache = tmp_path / "requirements" if opt_in else None
    calls = []

    def tailor(source, description, runnable, measurements, **kwargs):
        calls.append((source, description, runnable, measurements, kwargs))
        return source, TailoringReport()

    monkeypatch.setattr(cv_tailoring, "tailor_with_report", tailor)
    options = {"job_cache": cache, "refresh_job_analysis": True} if opt_in else {}
    result = cv_generator.tailor_cv(
        cv, "Python required", llm=llm, diagnostics=diagnostics, **options
    )
    assert result == cv
    assert calls == [
        (
            cv,
            "Python required",
            llm,
            diagnostics,
            {
                "job_cache": cache,
                "refresh_job_analysis": opt_in,
                "matching_cache": None,
                "refresh_matching": False,
                "model_identity": None,
                "model_name": "deepseek-v4.1-flash:1214",
                "retries": 0,
            },
        )
    ]


def test_default_model_is_current_winner():
    assert cv_generator.MODEL == "deepseek-v4.1-flash:1214"


def test_cli_can_disable_matching_cache(tmp_path, monkeypatch):
    from assistant import cv_tailoring

    source = tmp_path / "source.json"
    source.write_text(CV(name="Example").model_dump_json())
    job = tmp_path / "job.txt"
    job.write_text("Python")
    calls = []

    def tailor(cv, description, llm, **kwargs):
        calls.append(kwargs)
        return cv, TailoringReport()

    monkeypatch.setattr(cv_generator, "local_llm", lambda model, **kwargs: object())
    monkeypatch.setattr(cv_tailoring, "tailor_with_report", tailor)
    monkeypatch.setattr(cv_generator, "write_pdf", lambda latex, path: path.write_text(latex))
    monkeypatch.setattr(
        cv_generator,
        "local_model_identity",
        lambda llm: pytest.fail("Disabled cache must not look up model metadata"),
    )
    cli.main(
        [
            "generate",
            "--cv",
            str(source),
            "--job",
            str(job),
            "--output",
            str(tmp_path / "cv.pdf"),
            "--no-matching-cache",
        ]
    )
    assert calls[0]["matching_cache"] is None
    assert calls[0]["model_identity"] is None


def test_cli_matching_refresh_requires_job(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "generate",
                "--cv",
                "missing.json",
                "--output",
                "cv.pdf",
                "--refresh-matching",
            ]
        )
    assert exc.value.code == 2
    assert "--refresh-matching requires --job" in capsys.readouterr().err
