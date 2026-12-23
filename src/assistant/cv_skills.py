"""Evidence-backed skill discovery and profile/JD-aware section selection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from assistant.cv_tailoring_core import EvidenceItem, TailoringReport, normalized


@dataclass(frozen=True)
class SkillDefinition:
    """A curated skill label with aliases used only to find CV evidence."""

    label: str
    aliases: tuple[str, ...]
    profiles: tuple[str, ...]
    coolness: float


@dataclass(frozen=True)
class SkillCandidate:
    item: EvidenceItem
    profile_score: float
    cool_score: float
    jd_score: float = 0.0
    mentioned_in_jd: bool = False
    from_source_skills: bool = False

    @property
    def score(self) -> float:
        source_bonus = 1.0 if self.from_source_skills else 0.0
        return round(self.profile_score * 1.5 + self.cool_score + source_bonus, 3)


@dataclass(frozen=True)
class SkillSelection:
    items: list[EvidenceItem]
    contextual_ids: list[str]
    scores: dict[str, float]


AI_PROFILE = "ai-engineering-agentic"
ML_PROFILE = "ml-engineering-pipelines"
GENERIC_PROFILE = "generic-ml"


# This is a vocabulary for recognising evidence, not a list of claims. A
# curated label is emitted only after one of its aliases appears in the CV.
SKILL_LIBRARY: tuple[SkillDefinition, ...] = (
    SkillDefinition(
        "Agentic AI",
        ("agentic", "agent", "multi-agent", "multi agent"),
        (AI_PROFILE, GENERIC_PROFILE),
        10.0,
    ),
    SkillDefinition(
        "Tool Calling",
        ("tool calling", "function calling", "tool use"),
        (AI_PROFILE, GENERIC_PROFILE),
        9.0,
    ),
    SkillDefinition(
        "Agent Orchestration",
        ("agent orchestration", "workflow orchestration", "orchestration"),
        (AI_PROFILE, GENERIC_PROFILE),
        8.5,
    ),
    SkillDefinition(
        "MCP", ("mcp", "model context protocol"), (AI_PROFILE, GENERIC_PROFILE), 9.5
    ),
    SkillDefinition(
        "RAG",
        ("rag", "retrieval augmented generation", "retrieval-augmented generation"),
        (AI_PROFILE, GENERIC_PROFILE),
        9.5,
    ),
    SkillDefinition(
        "Vector Databases",
        (
            "vector database",
            "vector store",
            "chromadb",
            "pinecone",
            "weaviate",
            "qdrant",
            "faiss",
        ),
        (AI_PROFILE, GENERIC_PROFILE),
        8.5,
    ),
    SkillDefinition(
        "Embeddings", ("embedding", "embeddings"), (AI_PROFILE, GENERIC_PROFILE), 8.0
    ),
    SkillDefinition(
        "Semantic Search", ("semantic search",), (AI_PROFILE, GENERIC_PROFILE), 7.5
    ),
    SkillDefinition(
        "Reranking",
        ("reranking", "re-ranking", "re ranking"),
        (AI_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "LLMs", ("llm", "large language model"), (AI_PROFILE, GENERIC_PROFILE), 9.0
    ),
    SkillDefinition(
        "Generative AI",
        ("generative ai", "genai", "gen ai"),
        (AI_PROFILE, GENERIC_PROFILE),
        9.0,
    ),
    SkillDefinition(
        "Prompt Engineering",
        ("prompt engineering",),
        (AI_PROFILE, GENERIC_PROFILE),
        7.0,
    ),
    SkillDefinition(
        "LLM Evaluation",
        ("llm evaluation", "evaluating llms", "llm benchmarking"),
        (AI_PROFILE, GENERIC_PROFILE),
        8.0,
    ),
    SkillDefinition(
        "Guardrails", ("guardrail", "guardrails"), (AI_PROFILE, GENERIC_PROFILE), 7.5
    ),
    SkillDefinition(
        "LLM Observability",
        ("llm observability", "model usage monitoring"),
        (AI_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "LangChain", ("langchain", "lang chain"), (AI_PROFILE, GENERIC_PROFILE), 7.5
    ),
    SkillDefinition(
        "LlamaIndex", ("llamaindex", "llama index"), (AI_PROFILE, GENERIC_PROFILE), 7.5
    ),
    SkillDefinition(
        "Hugging Face",
        ("hugging face", "huggingface"),
        (AI_PROFILE, GENERIC_PROFILE),
        7.0,
    ),
    SkillDefinition(
        "Fine-Tuning",
        ("fine-tuning", "fine tuning", "finetuning"),
        (AI_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "NLP",
        ("nlp", "natural language processing"),
        (AI_PROFILE, GENERIC_PROFILE),
        6.5,
    ),
    SkillDefinition("Ollama", ("ollama",), (AI_PROFILE, GENERIC_PROFILE), 6.5),
    SkillDefinition(
        "scikit-learn",
        ("scikit-learn", "scikit learn", "sklearn"),
        (ML_PROFILE, GENERIC_PROFILE),
        8.0,
    ),
    SkillDefinition("XGBoost", ("xgboost",), (ML_PROFILE, GENERIC_PROFILE), 8.0),
    SkillDefinition("LightGBM", ("lightgbm",), (ML_PROFILE, GENERIC_PROFILE), 7.5),
    SkillDefinition("CatBoost", ("catboost",), (ML_PROFILE, GENERIC_PROFILE), 7.5),
    SkillDefinition(
        "Feature Engineering",
        ("feature engineering",),
        (ML_PROFILE, GENERIC_PROFILE),
        8.0,
    ),
    SkillDefinition(
        "Cross-Validation",
        ("cross-validation", "cross validation"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.0,
    ),
    SkillDefinition(
        "Model Evaluation",
        ("model evaluation", "evaluating models"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "Experiment Tracking",
        ("experiment tracking",),
        (ML_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition("MLflow", ("mlflow",), (ML_PROFILE, GENERIC_PROFILE), 7.0),
    SkillDefinition(
        "Model Serving",
        ("model serving", "model deployment", "inference service"),
        (ML_PROFILE, GENERIC_PROFILE),
        8.0,
    ),
    SkillDefinition(
        "Batch Inference", ("batch inference",), (ML_PROFILE, GENERIC_PROFILE), 7.5
    ),
    SkillDefinition(
        "Real-Time Inference",
        ("real-time inference", "realtime inference", "online inference"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition("MLOps", ("mlops", "ml ops"), (ML_PROFILE, GENERIC_PROFILE), 8.0),
    SkillDefinition(
        "Model Monitoring",
        ("model monitoring", "model observability"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "Recommender Systems",
        ("recommender system", "recommender model", "recommendation system"),
        (ML_PROFILE, GENERIC_PROFILE),
        8.0,
    ),
    SkillDefinition(
        "Demand Forecasting",
        ("demand forecasting", "sales forecasting", "forecasting model"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.5,
    ),
    SkillDefinition(
        "Data Pipelines",
        ("data pipeline", "etl pipeline", "elt pipeline"),
        (ML_PROFILE, GENERIC_PROFILE),
        6.5,
    ),
    SkillDefinition(
        "Distributed Data Processing",
        ("distributed data processing", "distributed computing", "distributed data"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.0,
    ),
    SkillDefinition("PySpark", ("pyspark",), (ML_PROFILE, GENERIC_PROFILE), 6.5),
    SkillDefinition(
        "Apache Spark", ("apache spark", "spark"), (ML_PROFILE, GENERIC_PROFILE), 6.5
    ),
    SkillDefinition("Databricks", ("databricks",), (ML_PROFILE, GENERIC_PROFILE), 6.0),
    SkillDefinition(
        "Apache Airflow",
        ("apache airflow", "airflow"),
        (ML_PROFILE, GENERIC_PROFILE),
        6.0,
    ),
    SkillDefinition(
        "dbt", ("dbt", "data build tool"), (ML_PROFILE, GENERIC_PROFILE), 5.5
    ),
    SkillDefinition(
        "Data Quality",
        ("data quality", "data validation"),
        (ML_PROFILE, GENERIC_PROFILE),
        6.0,
    ),
    SkillDefinition(
        "Classification", ("classification",), (ML_PROFILE, GENERIC_PROFILE), 5.5
    ),
    SkillDefinition("Regression", ("regression",), (ML_PROFILE, GENERIC_PROFILE), 5.5),
    SkillDefinition(
        "Time Series Forecasting", ("time series",), (ML_PROFILE, GENERIC_PROFILE), 6.0
    ),
    SkillDefinition(
        "Production ML",
        ("production ml", "production machine learning"),
        (ML_PROFILE, GENERIC_PROFILE),
        7.0,
    ),
    SkillDefinition("Docker", ("docker",), (ML_PROFILE, GENERIC_PROFILE), 4.5),
    SkillDefinition(
        "Kubernetes", ("kubernetes", "k8s"), (ML_PROFILE, GENERIC_PROFILE), 4.5
    ),
    SkillDefinition(
        "CI/CD",
        (
            "ci cd",
            "continuous integration",
            "continuous delivery",
            "continuous deployment",
        ),
        (ML_PROFILE, GENERIC_PROFILE),
        5.0,
    ),
    SkillDefinition(
        "Infrastructure as Code",
        ("infrastructure as code", "iac", "terraform"),
        (ML_PROFILE, GENERIC_PROFILE),
        5.0,
    ),
    SkillDefinition(
        "Git", ("git", "version control"), (ML_PROFILE, GENERIC_PROFILE), 2.0
    ),
    SkillDefinition(
        "Python", ("python",), (AI_PROFILE, ML_PROFILE, GENERIC_PROFILE), 5.0
    ),
    SkillDefinition("SQL", ("sql",), (AI_PROFILE, ML_PROFILE, GENERIC_PROFILE), 4.5),
)


_NEGATIVE_EVIDENCE = re.compile(
    r"\b(?:no experience|not (?:used|using|worked)|never (?:used|worked)|"
    r"without experience|lack(?:ing)? (?:experience|knowledge)|unfamiliar)\b"
)
_EVIDENCE_SECTIONS = {"summary", "skills", "experience"}


def _tokens(text: str) -> list[str]:
    value = normalized(text).replace("&", " and ")
    value = re.sub(r"[-_/]+", " ", value)
    value = re.sub(r"[^\w+#]+", " ", value)
    return value.split()


def _contains_phrase(text: str, phrase: str) -> bool:
    haystack = _tokens(text)
    needle = _tokens(phrase)
    if not needle or len(needle) > len(haystack):
        return False
    for start in range(len(haystack) - len(needle) + 1):
        candidate = haystack[start : start + len(needle)]
        if candidate[:-1] != needle[:-1]:
            continue
        last, expected = candidate[-1], needle[-1]
        if last == expected or last in {expected + "s", expected + "es"}:
            return True
    return False


def _definition_matches_text(definition: SkillDefinition, text: str) -> bool:
    return any(_contains_phrase(text, alias) for alias in definition.aliases)


def _skill_term_score(text: str, weights: tuple[tuple[str, float], ...]) -> float:
    score = 0.0
    seen: set[tuple[str, ...]] = set()
    for term, weight in weights:
        tokens = _tokens(term)
        if tokens and tokens[-1].endswith("s") and len(tokens[-1]) > 3:
            tokens[-1] = tokens[-1][:-1]
        key = tuple(tokens)
        if key in seen:
            continue
        seen.add(key)
        if _contains_phrase(text, term):
            score += weight
    return score


def _profile_coolness(definition: SkillDefinition, profile_id: str) -> float:
    if profile_id == GENERIC_PROFILE or profile_id in definition.profiles:
        return definition.coolness
    return round(definition.coolness * 0.3, 3)


def _definitions_for_label(label: str) -> list[SkillDefinition]:
    return [item for item in SKILL_LIBRARY if _definition_matches_text(item, label)]


def _source_skill_exists(
    definition: SkillDefinition, source_skills: list[EvidenceItem]
) -> bool:
    return any(
        _definition_matches_text(definition, item.text) for item in source_skills
    )


def _supporting_ids(
    definition: SkillDefinition, evidence: list[EvidenceItem]
) -> list[str]:
    result = []
    for item in evidence:
        if (
            item.section not in _EVIDENCE_SECTIONS
            or item.id.startswith("skills/derived/")
            or "/groups/" in item.id
        ):
            continue
        if _NEGATIVE_EVIDENCE.search(normalized(item.text)):
            continue
        if _definition_matches_text(definition, item.text):
            result.append(item.id)
    return list(dict.fromkeys(result))


def _phrase_supporting_ids(phrase: str, evidence: list[EvidenceItem]) -> list[str]:
    result = []
    for item in evidence:
        if (
            item.section not in _EVIDENCE_SECTIONS
            or item.id.startswith("skills/derived/")
            or "/groups/" in item.id
        ):
            continue
        if _NEGATIVE_EVIDENCE.search(normalized(item.text)):
            continue
        if _contains_phrase(item.text, phrase):
            result.append(item.id)
    return list(dict.fromkeys(result))


def _requirement_text(report: TailoringReport) -> dict[str, str]:
    result = {}
    for requirement in report.requirements:
        parts = [requirement.text, requirement.quote]
        for criterion in requirement.criteria:
            parts.extend([criterion.text, criterion.quote, *criterion.options])
        result[requirement.id] = " ".join(parts)
    return result


def _jd_metadata(
    candidate: SkillCandidate,
    report: TailoringReport,
    requirement_text: dict[str, str],
) -> tuple[float, bool]:
    matches = {match.requirement_id: match for match in report.matches}
    labels = [candidate.item.text]
    labels.extend(
        alias
        for item in _definitions_for_label(candidate.item.text)
        for alias in item.aliases
    )
    score = 0.0
    mentioned = False
    for requirement in report.requirements:
        text = requirement_text.get(requirement.id, "")
        if not any(_contains_phrase(text, label) for label in labels):
            continue
        mentioned = True
        match = matches.get(requirement.id)
        credit = (
            1.0
            if match is not None and match.status == "direct"
            else 0.75 if match is not None and match.status == "partial" else 0.6
        )
        score += report.rubric.weight(requirement) * credit
    return round(score, 3), mentioned


def _candidates(
    report: TailoringReport,
    *,
    profile_id: str,
    weights: tuple[tuple[str, float], ...],
    selected_text: str = "",
) -> list[SkillCandidate]:
    source_skills = [
        item
        for item in report.evidence
        if item.section == "skills" and not item.id.startswith("skills/derived/")
    ]
    candidates: list[SkillCandidate] = []
    requirement_text = _requirement_text(report)
    seen_labels: set[str] = set()

    def add_candidate(
        item: EvidenceItem,
        *,
        coolness: float,
        from_source_skills: bool,
    ) -> None:
        key = " ".join(_tokens(item.text))
        if not key or key in seen_labels:
            return
        seen_labels.add(key)
        profile_score = round(
            _skill_term_score(item.text, weights)
            + (
                1.0
                if selected_text and _contains_phrase(selected_text, item.text)
                else 0.0
            ),
            3,
        )
        candidate = SkillCandidate(
            item=item,
            profile_score=profile_score,
            cool_score=round(coolness, 3),
            from_source_skills=from_source_skills,
        )
        jd_score, mentioned = _jd_metadata(candidate, report, requirement_text)
        candidates.append(
            SkillCandidate(
                item=item,
                profile_score=candidate.profile_score,
                cool_score=candidate.cool_score,
                jd_score=jd_score,
                mentioned_in_jd=mentioned,
                from_source_skills=from_source_skills,
            )
        )

    for item in source_skills:
        definitions = _definitions_for_label(item.text)
        coolness = max(
            (_profile_coolness(item, profile_id) for item in definitions),
            default=0.0,
        )
        add_candidate(item, coolness=coolness, from_source_skills=True)

    for index, definition in enumerate(SKILL_LIBRARY):
        if _source_skill_exists(definition, source_skills):
            continue
        ids = _supporting_ids(definition, report.evidence)
        if not ids:
            continue
        item = EvidenceItem(
            id=f"skills/derived/{index}",
            section="skills",
            text=definition.label,
            source_ids=ids,
        )
        add_candidate(
            item,
            coolness=_profile_coolness(definition, profile_id),
            from_source_skills=False,
        )

    # Requirement options are source-quoted by the parser. Preserve named tools
    # that are outside the curated vocabulary when the CV explicitly mentions
    # them, instead of silently dropping an otherwise useful JD skill.
    for req_index, requirement in enumerate(report.requirements):
        for crit_index, criterion in enumerate(requirement.criteria):
            if criterion.kind != "technology":
                continue
            for option_index, option in enumerate(criterion.options):
                label = " ".join(option.split()).strip(" .,:;()")
                if not label or len(_tokens(label)) > 6:
                    continue
                if _definitions_for_label(label):
                    continue
                ids = _phrase_supporting_ids(label, report.evidence)
                if not ids:
                    continue
                item = EvidenceItem(
                    id=f"skills/requirement/{req_index}/{crit_index}/{option_index}",
                    section="skills",
                    text=label,
                    source_ids=ids,
                )
                add_candidate(item, coolness=0.0, from_source_skills=False)
    return candidates


def _interleave(
    primary: list[SkillCandidate],
    secondary: list[SkillCandidate],
    limit: int,
) -> list[SkillCandidate]:
    """Keep some non-JD skills visible even when the page trims the section."""
    result: list[SkillCandidate] = []
    primary_index = 0
    secondary_index = 0
    while len(result) < limit and (
        primary_index < len(primary) or secondary_index < len(secondary)
    ):
        for _ in range(3):
            if len(result) >= limit or primary_index >= len(primary):
                break
            result.append(primary[primary_index])
            primary_index += 1
        if len(result) < limit and secondary_index < len(secondary):
            result.append(secondary[secondary_index])
            secondary_index += 1
    return result


def _finish(
    selected: list[SkillCandidate],
    *,
    contextual: set[str],
    report: TailoringReport,
) -> SkillSelection:
    deduplicated = []
    seen_concepts: set[str] = set()
    for candidate in selected:
        concept = _skill_concept(candidate.item.text)
        if concept in seen_concepts:
            continue
        seen_concepts.add(concept)
        deduplicated.append(candidate)
    selected = deduplicated
    evidence_ids = {item.id for item in report.evidence}
    for candidate in selected:
        if candidate.item.id not in evidence_ids:
            report.evidence.append(candidate.item)
            evidence_ids.add(candidate.item.id)
    return SkillSelection(
        items=[candidate.item for candidate in selected],
        contextual_ids=[
            candidate.item.id
            for candidate in selected
            if candidate.item.id in contextual
        ],
        scores={candidate.item.id: candidate.score for candidate in selected},
    )


def _skill_concept(label: str) -> str:
    """Collapse labels that communicate the same skill to the reader."""
    key = " ".join(_tokens(label))
    if key in {"azure", "microsoft azure"}:
        return "azure"
    return key


def select_job_skills(
    report: TailoringReport,
    *,
    profile_id: str,
    weights: tuple[tuple[str, float], ...],
    limit: int,
) -> SkillSelection:
    """Mix supported JD requirements with relevant skills the JD omitted."""
    candidates = _candidates(report, profile_id=profile_id, weights=weights)
    jd = sorted(
        (item for item in candidates if item.mentioned_in_jd),
        key=lambda item: (-item.jd_score, -item.score, item.item.id),
    )
    unmentioned = sorted(
        (item for item in candidates if not item.mentioned_in_jd),
        key=lambda item: (-item.score, item.item.id),
    )
    # Keep a small amount of broader context, but reserve most slots for
    # requirements the job explicitly names.
    reserve = min(max(1, limit // 6), 2, len(unmentioned))
    primary = jd[: max(0, limit - reserve)]
    secondary = unmentioned[:reserve]
    chosen = _interleave(primary, secondary, limit)
    chosen_ids = {item.item.id for item in chosen}
    if len(chosen) < limit:
        remaining = sorted(
            (item for item in candidates if item.item.id not in chosen_ids),
            key=lambda item: (-item.score, -item.jd_score, item.item.id),
        )
        chosen.extend(remaining[: limit - len(chosen)])
    contextual = {item.item.id for item in secondary}
    return _finish(chosen, contextual=contextual, report=report)


def select_profile_skills(
    report: TailoringReport,
    *,
    profile_id: str,
    weights: tuple[tuple[str, float], ...],
    limit: int,
    selected_text: str = "",
) -> SkillSelection:
    """Select cool, profile-relevant skills from evidence with no JD."""
    candidates = _candidates(
        report,
        profile_id=profile_id,
        weights=weights,
        selected_text=selected_text,
    )
    ranked = sorted(
        candidates,
        key=lambda item: (-item.score, item.item.id),
    )
    return _finish(ranked[:limit], contextual=set(), report=report)
