"""Audited CV rewriting with source-cited drafts and independent review."""

from __future__ import annotations

import json
import re

from langchain_core.runnables import Runnable
from pydantic import ValidationError

from assistant.cv_generator import (
    CLIENT_PREFIX,
    CV,
    TailorDiagnostics,
    unsupported_terms,
)
from assistant.cv_tailoring_core import (
    Draft,
    DraftSentence,
    EvidenceItem,
    ModelOutputError,
    Review,
    RewriteAudit,
    SentenceVerdict,
    TailoringReport,
    normalized,
    request,
)

NUMBERS = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:%|\+)?")
FIRST_PERSON = re.compile(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Ww]e|[Uu]s|[Oo]ur|[Oo]urs)\b")
FIRST_PERSON_START = re.compile(r"^(?:I|Me|My|Mine|We|Us|Our|Ours)\b", re.IGNORECASE)
THIRD_PERSON_CANDIDATE = re.compile(r"\bthe (?:candidate|applicant)\b", re.IGNORECASE)
TARGETED_SUMMARY_MAX_SENTENCES = 3
TARGETED_SUMMARY_MAX_WORDS = 80
TARGETED_SUMMARY_MIN_STANDALONE_WORDS = 20


def mechanical_rejection(sentence: DraftSentence, sources: list[EvidenceItem]) -> str:
    source = "\n".join(item.text + "\n" + item.context for item in sources)
    new_numbers = set(NUMBERS.findall(sentence.text)) - set(NUMBERS.findall(source))
    if new_numbers:
        return "New numerical claims absent from cited evidence: " + ", ".join(
            sorted(new_numbers)
        )
    terms = [
        term
        for term in unsupported_terms(sentence.text, source)
        if term.casefold() not in {"i", "me", "my", "mine", "we", "us", "our", "ours"}
    ]
    if terms:
        return "Named terms absent from cited evidence: " + ", ".join(terms)
    if sentence.target_id != "summary":
        if FIRST_PERSON_START.match(sentence.text.strip()):
            return "Experience bullets must not begin with first-person pronouns."
        prefix = CLIENT_PREFIX.match(sources[0].text)
        if prefix and not sentence.text.startswith(prefix.group()):
            return "The rewrite removed or changed an original context prefix."
    return ""


def summary_voice_rejection(original: str, proposed: str) -> str:
    if FIRST_PERSON.search(original) and (
        not FIRST_PERSON.search(proposed) or THIRD_PERSON_CANDIDATE.search(proposed)
    ):
        return "Summary changed the source's first-person voice."
    return ""


def _summary_focus(report: TailoringReport, limit: int = 5) -> list[dict]:
    """Return the strongest supported job themes for a targeted summary."""
    matches = {match.requirement_id: match for match in report.matches}
    importance_rank = {
        "required": 0,
        "eligibility": 1,
        "preferred": 2,
        "responsibility": 3,
    }
    status_rank = {"direct": 0, "partial": 1}
    candidates = []
    for requirement in report.requirements:
        match = matches.get(requirement.id)
        if match is None or match.status not in status_rank:
            continue
        candidates.append(
            (
                status_rank[match.status],
                importance_rank.get(requirement.importance, 9),
                report.rubric.weight(requirement),
                requirement.id,
                requirement,
                match,
            )
        )
    candidates.sort(key=lambda item: item[:4])
    return [
        {
            "requirement_id": requirement.id,
            "importance": requirement.importance,
            "status": match.status,
            "text": requirement.text,
        }
        for _, _, _, _, requirement, match in candidates[:limit]
    ]


def _targeted_summary_rejection(
    original: str,
    summaries: list[DraftSentence],
    *,
    job_specific: bool,
) -> str:
    if not job_specific or not summaries:
        return ""
    if len(summaries) > 4:
        return "Job-specific summary must contain at most four sentences."
    proposed = " ".join(sentence.text for sentence in summaries)
    if normalized(proposed) == normalized(original):
        return "Job-specific summary repeated the source summary unchanged."
    if all(set(sentence.source_ids) <= {"summary/0"} for sentence in summaries):
        return "Job-specific summary did not cite selected role or skill evidence."
    return ""


def _compact_targeted_summary(
    summaries: list[DraftSentence],
) -> list[DraftSentence]:
    """Keep an ordered, verified summary subset within the target budget."""
    selected = []
    word_count = 0
    for sentence in summaries:
        sentence_words = len(sentence.text.split())
        if len(selected) >= TARGETED_SUMMARY_MAX_SENTENCES:
            break
        if selected and word_count + sentence_words > TARGETED_SUMMARY_MAX_WORDS:
            break
        selected.append(sentence)
        word_count += sentence_words
    return selected


def rewrite_schema(
    targets: list[EvidenceItem], summary_ids: list[str], summary: bool
) -> dict:
    text = {"type": "string", "minLength": 1}
    bullets = {}
    for target in targets:
        bullets[target.id] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["source_ids", "text"],
            "properties": {
                "source_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": {"type": "string", "enum": [target.id]},
                },
                "text": text,
            },
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["bullets", "summary_sentences"],
        "properties": {
            "bullets": {
                "type": "object",
                "additionalProperties": False,
                "required": list(bullets),
                "properties": bullets,
            },
            "summary_sentences": {
                "type": "array",
                "maxItems": 6 if summary else 0,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "source_ids", "text"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "enum": [f"summary/{i}" for i in range(6)],
                        },
                        "source_ids": {
                            "type": "array",
                            "minItems": 1,
                            "uniqueItems": True,
                            "items": {"type": "string", "enum": summary_ids},
                        },
                        "text": text,
                    },
                },
            },
        },
    }


def rewrite_review_schema(ids: list[str]) -> dict:
    verdict = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "reason"],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["supported", "unsupported", "unclear"],
            },
            "reason": {"type": "string", "minLength": 1, "pattern": r"^[^\s]+$"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["verdicts"],
        "properties": {
            "verdicts": {
                "type": "object",
                "additionalProperties": False,
                "required": ids,
                "properties": {sid: verdict for sid in ids},
            }
        },
    }


def capture_rewrite_response(raw: list[str], response: str) -> str:
    """Normalize rewrite JSON while rejecting duplicate keys and trailing prose.

    Some cloud responses append extra closing braces after a complete JSON
    object. Accept at most two such braces, but keep rejecting arbitrary trailing
    text or a second object.
    """
    raw.append(response)

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            result[key] = {"duplicate_json_key": key} if key in result else value
        return result

    try:
        text = response.strip()
        decoder = json.JSONDecoder(object_pairs_hook=unique_pairs)
        value, end = decoder.raw_decode(text)
        trailing = text[end:].strip()
        if trailing and (len(trailing) > 2 or set(trailing) != {"}"}):
            return response
        return json.dumps(value)
    except ValueError, TypeError:
        return response


def rewrite(
    cv: CV,
    llm: Runnable,
    report: TailoringReport,
    selected: list[EvidenceItem],
    description: str | None,
    diagnostics: TailorDiagnostics | None,
    *,
    target_context: str | None = None,
    rewrite_summary: bool | None = None,
    merge_similar: bool = False,
    retries: int = 0,
) -> CV:
    """Rewrite selected evidence while preserving its source and voice.

    ``description`` is a job description for targeted runs. Generic profiles use
    ``target_context`` for positioning while keeping the source summary fixed.
    Callers can explicitly opt into summary rewriting.
    """
    if rewrite_summary is None:
        rewrite_summary = description is not None
    effective_context = target_context or description
    originals = {item.id: item for item in report.evidence}
    targets = [item for item in selected if item.section == "experience"]
    summary_evidence = list(selected)
    if description is None:
        summary_evidence += [
            item for item in report.evidence if item.section == "summary"
        ]
    data = {
        "job_description": description,
        "target_context": target_context,
        "bullet_targets": [item.model_dump() for item in targets],
        "summary_evidence": [item.model_dump() for item in summary_evidence],
    }
    job_specific_summary = description is not None
    if job_specific_summary:
        data["summary_focus"] = _summary_focus(report)
    summary_sources = {item["id"] for item in data["summary_evidence"]}
    raw_draft: list[str] = []
    raw_review: list[str] = []
    problems: list[str] = []
    audits: list[RewriteAudit] = []
    candidates: list[DraftSentence] = []
    summaries: list[DraftSentence] = []
    summary_invalid = False

    def record_audit(
        target: str, sources: list[str], proposed: str, status: str, reason: str
    ):
        original = cv.summary if target == "summary" else originals[target].text
        entry = RewriteAudit(
            target_id=target,
            source_ids=sources,
            original=original,
            proposed=proposed,
            exported=proposed if status == "accepted" else original,
            status=status,
            reason=reason,
        )
        audits.append(entry)
        return entry

    batch_size = 5
    batches = [targets[i : i + batch_size] for i in range(0, len(targets), batch_size)]
    final_draft = Draft(bullets={}, summary_sentences=[])
    draft = None
    granite42_first_person_summary = (
        getattr(llm, "model", None) == "granite4.2:3b"
        and rewrite_summary
        and FIRST_PERSON.search(cv.summary)
    )

    for i, batch in enumerate(batches):
        data["bullet_targets"] = [item.model_dump() for item in batch]
        try:
            draft_schema = rewrite_schema(
                batch,
                sorted({item["id"] for item in data["summary_evidence"]}),
                rewrite_summary,
            )
            if granite42_first_person_summary and i == 0:
                summary_schema = draft_schema["properties"]["summary_sentences"]
                summary_schema["maxItems"] = 6
                summary_schema["items"]["properties"]["text"]["pattern"] = r"^(I |My )"
            summary_instruction = "Return an empty summary_sentences list."
            if rewrite_summary and i == 0:
                summary_instruction = (
                    "Also propose two to three summary_sentences entries, each "
                    "with a unique id from summary/0 through summary/5, text, and "
                    "source_ids from summary_evidence. All claims must be fully "
                    "supported by those citations; do not infer leadership, experience "
                    "duration, expertise or production deployment. Preserve the "
                    "original summary voice. Keep the proposed summary concise. "
                    "Do not insert target keywords without citing candidate evidence "
                    "for each claim. "
                    "Never mention a hiring company."
                )
                if job_specific_summary:
                    summary_instruction += (
                        " This is a job-targeted professional profile. Write a cohesive "
                        "professional narrative that leads with a role-aligned technical "
                        "identity, supports it with the strongest evidence from "
                        "summary_focus and selected experience, and omits details that do "
                        "not help this job. Sound like a concise senior engineer, not a "
                        "list of projects or a keyword inventory. Prefer strategic impact, "
                        "core methods and credible breadth; mention tools only when they "
                        "materially support the role. Vary sentence openings and connect "
                        "the sentences logically. Aim for two or three sentences and "
                        "roughly 45-80 words. Do not combine a tool, platform, domain or "
                        "outcome from one source with a claim from another unless the "
                        "cited source states that relationship explicitly. Do not combine "
                        "evidence from different employers or projects in one sentence. "
                        "Use the exact tool names and qualifiers present in the cited "
                        "sources. Avoid umbrella labels such as GenAI unless that exact "
                        "label appears in the citations."
                    )
                else:
                    summary_instruction += (
                        " This is a generic profile summary. Emphasize broad, relevant "
                        "strengths without mentioning a particular employer or vacancy."
                    )
                if FIRST_PERSON.search(cv.summary):
                    summary_instruction += (
                        " The source profile uses a professional first-person voice. "
                        "Use first person consistently, vary sentence openings, and avoid "
                        "repetitive 'I...' constructions or sentence fragments."
                    )
                if granite42_first_person_summary:
                    summary_instruction += (
                        " Preserve key points from the source summary in first-person "
                        "sentences (each beginning with 'I ' or 'My '). Cite sources that "
                        "explicitly support every named tool or practice; target wording "
                        "is context, never evidence."
                    )
            batch_draft = request(
                llm,
                Draft,
                "Rewrite every selected work-experience bullet into clear, concise, "
                "professional CV language, rather than merely selecting, reordering, "
                "or copying the source bullets. Use direct action verbs (e.g. 'Designed', "
                "'Implemented', 'Led'); NEVER start bullets with 'I', 'My', 'We', "
                "or any first-person pronouns. Remove wordiness, "
                "and improve sentence structure while preserving every factual detail. "
                "Highlight outcomes only when the original bullet states them; never "
                "invent impact or metrics to make a bullet sound stronger. Keep the "
                "original wording only when no safe wording improvement is possible. "
                + (
                    "Emphasize facts relevant to the target context without adding it "
                    "as candidate experience. "
                    if effective_context is not None
                    else "Use general-purpose wording without targeting a particular role. "
                )
                + (
                    "Some targets contain two closely related source bullets from the "
                    "same role. Merge each such target into one polished CV sentence, "
                    "or at most two sentences, incorporating every material fact from "
                    "all supplied source text. Do not merge across roles or turn grouped "
                    "engineering work into a claim of broader ownership. "
                    if merge_similar
                    else ""
                )
                + "Return bullets as an object keyed by EXACT bullet evidence IDs, with "
                "source_ids containing only that same ID and text. Never combine "
                + (
                    "unrelated bullets or projects, "
                    if merge_similar
                    else "different bullets/projects, "
                )
                + "borrow skills from other evidence, remove "
                "client prefixes, or change ownership, scale, tools, numbers or qualifiers. "
                "Each entry text may contain multiple sentences. "
                + (
                    (
                        "\nSummary instructions (for summary_sentences only, NOT for bullets): "
                        + summary_instruction
                    )
                    if summary_instruction != "Return an empty summary_sentences list."
                    else summary_instruction
                ),
                data,
                json_schema=draft_schema,
                transform_response=lambda response: capture_rewrite_response(
                    raw_draft, response
                ),
                stage="rewriting",
                retries=retries,
            )
            final_draft.bullets.update(batch_draft.bullets)
            if i == 0:
                final_draft.summary_sentences = batch_draft.summary_sentences
            draft = final_draft
        except ModelOutputError as exc:
            report.invalid_rewrite_response = (
                raw_draft[-1] if raw_draft else exc.response
            )
            problems.append(f"Invalid rewrite response: {exc}")
            for item in targets:
                record_audit(item.id, [item.id], "", "unclear", problems[-1])
            if rewrite_summary:
                record_audit(
                    "summary",
                    ["summary/0"] if cv.summary else [],
                    "",
                    "unclear",
                    problems[-1],
                )
            draft = None
            break

    if draft is not None:
        entries = [
            (
                {
                    **value,
                    "id": target,
                    "target_id": target,
                    **(
                        {"invalid_keyed_fields": True}
                        if set(value) - {"source_ids", "text"}
                        else {}
                    ),
                }
                if isinstance(value, dict)
                else {"target_id": target}
            )
            for target, value in draft.bullets.items()
        ]
        entries += [
            {**value, "target_id": "summary"} if isinstance(value, dict) else {}
            for value in draft.summary_sentences
        ]
        grouped: dict[str, list[object]] = {}
        id_counts: dict[str, int] = {}
        for entry in entries:
            if isinstance(entry, dict):
                target, sid = entry.get("target_id"), entry.get("id")
                if isinstance(target, str):
                    grouped.setdefault(target, []).append(entry)
                else:
                    problems.append("Rewrite entry has no identifiable target.")
                    summary_invalid = True
                if isinstance(sid, str):
                    id_counts[sid] = id_counts.get(sid, 0) + 1
            else:
                problems.append("Malformed rewrite entry has no identifiable target.")
                summary_invalid = True
        allowed = {item.id for item in targets}
        for target in grouped.keys() - allowed - {"summary"}:
            problems.append(f"Unexpected rewrite target: {target}.")
        if len(grouped.get("summary", [])) > 6:
            summary_invalid = True
            problems.append("The proposed summary exceeds six sentences.")

        for target in [item.id for item in targets] + (
            ["summary"] if "summary" in grouped else []
        ):
            values = grouped.get(target, [])
            if target != "summary" and len(values) != 1:
                reason = (
                    "Missing bullet target."
                    if not values
                    else "Duplicate bullet target."
                )
                problems.append(f"{target}: {reason}")
                record_audit(target, [target], "", "unclear", reason)
                continue
            for value in values:
                sentence = None
                try:
                    sentence = DraftSentence.model_validate(value)
                    if id_counts[sentence.id] != 1:
                        raise ValueError("Duplicate sentence ID.")
                    if target == "summary":
                        if (
                            not rewrite_summary
                            or not set(sentence.source_ids) <= summary_sources
                        ):
                            raise ValueError(
                                "Summary cites evidence outside its allowed sources."
                            )
                        if len(set(sentence.source_ids)) != len(sentence.source_ids):
                            raise ValueError("Duplicate summary source IDs.")
                    elif sentence.source_ids != [target]:
                        raise ValueError(
                            "Bullet rewrite must cite only its original bullet."
                        )
                except (ValidationError, ValueError) as exc:
                    reason = f"Invalid target entry: {exc}"
                    problems.append(f"{target}: {reason}")
                    sources = value.get("source_ids", [])
                    proposed = value.get("text", "")
                    record_audit(
                        target,
                        (
                            sentence.source_ids
                            if sentence
                            else (
                                sources
                                if isinstance(sources, list)
                                and all(isinstance(sid, str) for sid in sources)
                                else []
                            )
                        ),
                        (
                            sentence.text
                            if sentence
                            else (proposed if isinstance(proposed, str) else "")
                        ),
                        "unclear",
                        reason,
                    )
                    summary_invalid |= target == "summary"
                    continue
                if target == "summary":
                    summaries.append(sentence)
                rejection = mechanical_rejection(
                    sentence, [originals[sid] for sid in sentence.source_ids]
                )
                if rejection:
                    record_audit(
                        target,
                        sentence.source_ids,
                        sentence.text,
                        "rejected",
                        rejection,
                    )
                    report.invalid_rewrite_response = (
                        raw_draft[-1] if raw_draft else draft.model_dump_json()
                    )
                    summary_invalid |= target == "summary"
                elif target != "summary" and sentence.text == originals[target].text:
                    record_audit(
                        target,
                        sentence.source_ids,
                        sentence.text,
                        "accepted",
                        "Unchanged source.",
                    )
                else:
                    candidates.append(sentence)
        if problems:
            report.invalid_rewrite_response = (
                raw_draft[-1] if raw_draft else draft.model_dump_json()
            )

        summary_rejection = _targeted_summary_rejection(
            cv.summary,
            summaries,
            job_specific=job_specific_summary,
        )
        if summary_rejection:
            summary_invalid = True
            problems.append(summary_rejection)
            for sentence in summaries:
                record_audit(
                    "summary",
                    sentence.source_ids,
                    sentence.text,
                    "rejected",
                    summary_rejection,
                )
            summaries.clear()
            candidates = [
                candidate
                for candidate in candidates
                if candidate.target_id != "summary"
            ]

    verdicts: dict[str, SentenceVerdict] = {}
    if candidates:
        review_problem_count = len(problems)
        review_data = [
            {
                "sentence": sentence.model_dump(),
                "sources": [originals[sid].model_dump() for sid in sentence.source_ids],
            }
            for sentence in candidates
        ]
        try:
            review = request(
                llm,
                Review,
                "Independently fact-check EVERY proposed entry against ONLY its cited "
                "sources, including ALL claims in all its sentences. Return verdicts "
                "as an object keyed by the EXACT entry IDs, each with status and reason: "
                "supported only when every assertion is explicitly entailed; "
                "unsupported for invented/altered facts; unclear if uncertain. Scrutinize "
                "ownership (helped vs led), seniority, scope/scale, proficiency, tools, "
                "metrics, years, client identity, team vs individual work, and "
                "prototype vs production. Preserve factual qualifiers and all bullet "
                "details. Reject cross-project or cross-employer fact mixing. "
                + (
                    "Reject a grouped rewrite that omits a material fact supplied in "
                    "its target group. "
                    if merge_similar
                    else ""
                )
                + "A shared "
                "vocabulary is NOT proof of support. Do not trust supplied citations "
                "without reading them. Explain the verdict.",
                {"entries": review_data},
                json_schema=rewrite_review_schema([item.id for item in candidates]),
                transform_response=lambda response: capture_rewrite_response(
                    raw_review, response
                ),
                stage="rewrite_review",
                retries=retries,
            )
            entries = [
                (
                    {
                        **value,
                        "id": sid,
                        **(
                            {"invalid_keyed_fields": True}
                            if set(value) - {"status", "reason"}
                            else {}
                        ),
                    }
                    if isinstance(value, dict)
                    else {"id": sid}
                )
                for sid, value in review.verdicts.items()
            ]
            grouped_verdicts: dict[str, list[object]] = {}
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                    grouped_verdicts.setdefault(entry["id"], []).append(entry)
                else:
                    problems.append(
                        "Malformed review verdict without an identifiable ID."
                    )
            for sentence in candidates:
                values = grouped_verdicts.get(sentence.id, [])
                try:
                    if len(values) != 1:
                        raise ValueError(
                            "Missing review verdict."
                            if not values
                            else "Duplicate review verdict ID."
                        )
                    verdicts[sentence.id] = SentenceVerdict.model_validate(values[0])
                except (ValidationError, ValueError) as exc:
                    verdicts[sentence.id] = SentenceVerdict(
                        id=sentence.id,
                        status="unclear",
                        reason=f"Invalid review: {exc}",
                    )
                    problems.append(f"{sentence.id}: {exc}")
                    report.invalid_review_response = (
                        raw_review[-1] if raw_review else review.model_dump_json()
                    )
            if set(grouped_verdicts) - {item.id for item in candidates}:
                problems.append("Review included unexpected sentence IDs.")
                report.invalid_review_response = (
                    raw_review[-1] if raw_review else review.model_dump_json()
                )
        except ModelOutputError as exc:
            report.invalid_review_response = (
                raw_review[-1] if raw_review else exc.response
            )
            problems.append(f"Rewrite review failed: {exc}")
            verdicts = {
                item.id: SentenceVerdict(id=item.id, status="unclear", reason=str(exc))
                for item in candidates
            }
        if len(problems) > review_problem_count and raw_review:
            report.invalid_review_response = raw_review[-1]
        for sentence in candidates:
            verdict = verdicts[sentence.id]
            status = {
                "supported": "accepted",
                "unsupported": "rejected",
                "unclear": "unclear",
            }[verdict.status]
            record_audit(
                sentence.target_id,
                sentence.source_ids,
                sentence.text,
                status,
                verdict.reason,
            )

    accepted_summary_sentences = [
        sentence
        for sentence in summaries
        if verdicts.get(sentence.id) is not None
        and verdicts[sentence.id].status == "supported"
    ]
    accepted_summary_sentences = _compact_targeted_summary(
        accepted_summary_sentences
    )
    accepted_summary_texts = {
        sentence.text for sentence in accepted_summary_sentences
    }
    for audit in audits:
        if audit.target_id != "summary" or audit.status != "accepted":
            continue
        if audit.proposed in accepted_summary_texts:
            continue
        if any(sentence.text == audit.proposed for sentence in summaries):
            audit.status = "unclear"
            audit.reason = "Omitted to keep the targeted summary concise."
    voice_rejection = (
        summary_voice_rejection(
            cv.summary,
            " ".join(item.text for item in accepted_summary_sentences),
        )
        if accepted_summary_sentences
        else ""
    )
    if voice_rejection:
        summary_invalid = True
        for audit in audits:
            if audit.target_id == "summary" and audit.status == "accepted":
                audit.status = "rejected"
                audit.reason = voice_rejection
                audit.exported = cv.summary

    accepted_summary = bool(accepted_summary_sentences) and (
        (len(summaries) == 1 and not summary_invalid)
        or len(accepted_summary_sentences) >= 2
        or (
            len(accepted_summary_sentences) == 1
            and not summary_invalid
            and len(accepted_summary_sentences[0].text.split())
            >= TARGETED_SUMMARY_MIN_STANDALONE_WORDS
        )
    )
    output_bullets = {
        entry.target_id: entry.exported
        for entry in audits
        if entry.target_id != "summary"
    }
    summary = (
        " ".join(item.text for item in accepted_summary_sentences)
        if accepted_summary
        else cv.summary
    )
    if rewrite_summary and not accepted_summary:
        report.warnings.append(
            "Kept the source summary: proposed summary was missing or not fully supported."
        )
        for audit in audits:
            if audit.target_id == "summary":
                audit.exported = cv.summary
                if audit.status == "accepted":
                    audit.status = "unclear"
                    audit.reason = "Source summary kept because another summary sentence failed review."
        if not any(entry.target_id == "summary" for entry in audits):
            record_audit(
                "summary",
                ["summary/0"] if cv.summary else [],
                "",
                "unclear",
                "No summary sentences were proposed.",
            )
    report.rewrites.extend(audits)
    report.warnings.extend(problems)
    for audit in audits:
        if audit.status != "accepted":
            action = (
                "Omitted proposed summary sentence"
                if audit.target_id == "summary"
                else f"Kept original {audit.target_id}"
            )
            report.warnings.append(f"{action}: {audit.reason}")
    experience = [
        role.model_copy(
            update={
                "bullets": [
                    output_bullets.get(item.id, item.text)
                    for item in targets
                    if item.role_index == index
                ]
            }
        )
        for index, role in enumerate(cv.experience)
    ]
    if diagnostics is not None:
        diagnostics.summary_fallback = rewrite_summary and not accepted_summary
    return cv.model_copy(update={"experience": experience, "summary": summary})
