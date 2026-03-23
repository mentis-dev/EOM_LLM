"""Stakeholder Single-Step Two-Level Clustering Pipeline"""

import argparse
import asyncio
import io
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from enrichment import graph
from enrichment.configuration import Configuration
from enrichment.state import InputState
from stakeholder_pipeline.utils import parse_json_response, save_output

load_dotenv()

# WINDOWS UTF-8 FIX
if sys.platform.startswith("win"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
    os.environ["PYTHONIOENCODING"] = "utf-8"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("clustering.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def flatten_ecosystem_to_stakeholder_records(
    ecosystem_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Flatten ecosystem analysis JSON to per-stakeholder records."""
    eco_root = ecosystem_data.get("current_analysis_result", {}).get(
        "ecosystem_analysis", {}
    )
    stakeholders = eco_root.get("stakeholders", [])
    pain_points = eco_root.get("pain_points", [])
    relationships = eco_root.get("relationships", [])
    themes = eco_root.get("themes", [])
    theme_clusters = eco_root.get("theme_clusters", [])

    stakeholder_records = {}

    for sh in stakeholders:
        sh_id = sh["id"]
        sh_name = sh["name"]
        stakeholder_records[sh_name] = {
            "stakeholder_id": sh_id,
            "stakeholder_name": sh_name,
            "stakeholder_long_name": sh["long_name"],
            "category": sh["category"],
            "role": sh["role"],
            "hierarchy_level": sh["hierarchy_level"],
            # "confidence": sh["confidence"],
            # "original_names": sh["original_names"],
            "influence_scope": sh.get("influence_scope"),
            "intervention_capacity": sh.get("intervention_capacity"),
            "decision_authority": sh.get("decision_authority"),
            "resource_control": sh.get("resource_control"),
            "challenge_relevance_capacity": sh.get("challenge_relevance_capacity"),
            "cross_theme_connections": sh.get("cross_theme_connections"),
            "mentions": sh["mentions"],
            # Initialize related data lists
            "related_pain_points": [],
            "related_relationships_source": [],
            "related_relationships_target": [],
            "related_themes": [],
            "related_theme_clusters": [],
        }

    # Attach pain point info
    for pp in pain_points:
        pp_base = {
            "pain_point_id": pp["id"],
            "label": pp["label"],
            "category_pain_point": pp["category"],
            "description_pain_point": pp["description"],
            "hierarchy_level_pain_point": pp["hierarchy_level"],
            "severity": pp["severity"],
            "urgency": pp["urgency"],
            "intervention_difficulty": pp["intervention_difficulty"],
            "causing_stakeholders": pp.get("causing_stakeholders", []),
        }

        impacts = pp.get("stakeholder_impact", {})
        for name in pp.get("affected_stakeholders", []):
            if name in stakeholder_records:
                rec = stakeholder_records[name]
                row = {
                    **pp_base,
                    "pain_point_impact_text": impacts.get(name, ""),
                }
                rec["related_pain_points"].append(row)

    # Link relationships
    for rel in relationships:
        source = rel["source_stakeholder"]
        target = rel["target_stakeholder"]

        if source in stakeholder_records:
            stakeholder_records[source]["related_relationships_source"].append(
                {
                    "relationship_id": rel["id"],
                    "target": target,
                    "relationship_type": rel["relationship_type"],
                    "relationship_subtype": rel["relationship_subtype"],
                    "strength": rel["strength"],
                    "relationship_formality": rel["relationship_formality"],
                    "collaboration_potential": rel["collaboration_potential"],
                    "conflict_potential": rel["conflict_potential"],
                }
            )

        if target in stakeholder_records:
            stakeholder_records[target]["related_relationships_target"].append(
                {
                    "relationship_id": rel["id"],
                    "source": source,
                    "relationship_type": rel["relationship_type"],
                    "relationship_subtype": rel["relationship_subtype"],
                    "strength": rel["strength"],
                    "relationship_formality": rel["relationship_formality"],
                    "collaboration_potential": rel["collaboration_potential"],
                    "conflict_potential": rel["conflict_potential"],
                }
            )

    # Link themes (match by stakeholder name in related_stakeholders)
    for theme in themes:
        for sh_name in theme.get("related_stakeholders", []):
            if sh_name in stakeholder_records:
                stakeholder_records[sh_name]["related_themes"].append(
                    {
                        "theme_id": theme["id"],
                        "theme_name": theme["theme_name"],
                        "description": theme["description"],
                        "prevalence": theme["prevalence"],
                        "related_pain_points": theme["related_pain_points"],
                        "potential_challenges": theme["potential_challenges"],
                    }
                )

    # Link theme clusters (match themes within clusters)
    for cluster in theme_clusters:
        cluster_themes = cluster.get("themes", [])
        for _, record in stakeholder_records.items():
            matching_themes = [
                theme_name
                for theme_name in cluster_themes
                if any(
                    related_theme["theme_name"] == theme_name
                    for related_theme in record["related_themes"]
                )
            ]
            if matching_themes:
                record["related_theme_clusters"].append(
                    {
                        "cluster_name": cluster["cluster_name"],
                        "cluster_description": cluster["cluster_description"],
                        "matching_themes": matching_themes,  # Keep only matching themes for each sh
                    }
                )

    # Convert to list and sort by stakeholder ID
    result = list(stakeholder_records.values())
    result.sort(key=lambda record: record["stakeholder_id"])
    return result


@dataclass
class ClusteringConfig:
    model: str = "openai/gpt-4o"
    max_loops: int = 1
    output_dir: str = "output"


SINGLE_STEP_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "n_level1_clusters": {
            "type": "integer",
            "description": "The number of detailed stakeholder clusters chosen by the LLM.",
        },
        "n_level2_clusters": {
            "type": "integer",
            "description": "The number of higher-level super-clusters chosen by the LLM.",
        },
        "assignments": {
            "type": "array",
            "description": "Every stakeholder exactly once, with both Level 1 and Level 2 assignments.",
            "items": {
                "type": "object",
                "properties": {
                    "stakeholder_id": {
                        "type": "string",
                        "description": "EXACT stakeholder_id from input (case-sensitive match).",
                    },
                    "stakeholder": {
                        "type": "string",
                        "description": "EXACT stakeholder_name from input (case-sensitive match).",
                    },
                    "level1_cluster_id": {
                        "type": "integer",
                        "description": "Detailed cluster id for this stakeholder.",
                    },
                    "level1_cluster_label": {
                        "type": "string",
                        "description": "Short descriptive detailed-cluster label.",
                        "maxLength": 30,
                    },
                    "level1_reasoning": {
                        "type": "string",
                        "description": "Why this stakeholder belongs in the Level 1 cluster.",
                        "maxLength": 180,
                    },
                    "level2_cluster_id": {
                        "type": "integer",
                        "description": "Super-cluster id for the stakeholder's Level 1 cluster.",
                    },
                    "level2_cluster_label": {
                        "type": "string",
                        "description": "Descriptive macro-cluster label.",
                        "maxLength": 40,
                    },
                    "level2_reasoning": {
                        "type": "string",
                        "description": "Why this Level 1 cluster belongs in the Level 2 super-cluster.",
                        "maxLength": 180,
                    },
                },
                "required": [
                    "stakeholder_id",
                    "stakeholder",
                    "level1_cluster_id",
                    "level1_cluster_label",
                    "level2_cluster_id",
                    "level2_cluster_label",
                ],
            },
        },
    },
    "required": ["assignments"],
    "additionalProperties": False,
}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def llm_invoke(initial_state: InputState, llm_config: Dict[str, Any]) -> Dict:
    """Invoke the clustering graph with retries."""
    try:
        return await graph.ainvoke(initial_state, llm_config)
    except Exception as exc:
        logger.warning("LLM invoke failed: %s", exc)
        raise


def build_stakeholder_summaries(stakeholders: List[Dict[str, Any]]) -> List[str]:
    """Consolidated, informative summaries."""
    summaries = []

    for i, s in enumerate(stakeholders):
        sid = s.get("stakeholder_id", "")
        name = s.get("stakeholder_name", "")
        core = (
            f"#{i} Stakeholder ID:{sid} | "
            f'Stakeholder Name:"{name}" | '
            # f'Long Name:"{s.get("stakeholder_long_name", "")}" | '
            f"Category:{s.get('category', '')} | "
            f"Role:{s.get('role', '')} | "
            f"Hierarchy Level:{s.get('hierarchy_level', '')} | "
            f"Influence Scope:{s.get('influence_scope', '')} | "
            f"Intervention Capacity:{s.get('intervention_capacity', '')} | "
            f"Decision Authority:{s.get('decision_authority', '')} | "
            f"Resource Control:{s.get('resource_control', '')} | "
            f"Challenge Relevance:{s.get('challenge_relevance_capacity', '')} | "
            f"Cross-theme Connections:{s.get('cross_theme_connections', '')} | "
            f"Mentions:{s.get('mentions', 0)}"
        )

        # Pain points: keep all, with IDs, labels, and key fields
        pain_chunks = []
        for pp in s.get("related_pain_points", []):
            pain_chunks.append(
                " | ".join(
                    [
                        f"PainPointID:{pp.get('pain_point_id', '')}",
                        f"Label:{pp.get('label', '')}",
                        f"Category:{pp.get('category_pain_point', '')}",
                        f"Description:{pp.get('description_pain_point', '')}",
                        f"Hierarchy:{pp.get('hierarchy_level_pain_point', '')}",
                        f"Severity:{pp.get('severity', '')}",
                        f"Urgency:{pp.get('urgency', '')}",
                        f"InterventionDifficulty:{pp.get('intervention_difficulty', '')}",
                        f"CausingStakeholders:{', '.join(pp.get('causing_stakeholders', []) or [])}",
                        f"Impact:{pp.get('pain_point_impact_text', '')}",
                    ]
                )
            )
        pains_block = " || ".join(pain_chunks) if pain_chunks else ""

        # Relationships where stakeholder is source
        rel_source_chunks = []
        for r in s.get("related_relationships_source", []):
            rel_source_chunks.append(
                " | ".join(
                    [
                        f"RelID:{r.get('relationship_id', '')}",
                        f"Target:{r.get('target', '')}",
                        f"Type:{r.get('relationship_type', '')}",
                        f"Subtype:{r.get('relationship_subtype', '')}",
                        f"Strength:{r.get('strength', '')}",
                        f"Formality:{r.get('relationship_formality', '')}",
                        f"CollabPotential:{r.get('collaboration_potential', '')}",
                        f"ConflictPotential:{r.get('conflict_potential', '')}",
                    ]
                )
            )
        rel_source_block = " || ".join(rel_source_chunks) if rel_source_chunks else ""

        # Relationships where stakeholder is target
        rel_target_chunks = []
        for r in s.get("related_relationships_target", []):
            rel_target_chunks.append(
                " | ".join(
                    [
                        f"RelID:{r.get('relationship_id', '')}",
                        f"Source:{r.get('source', '')}",
                        f"Type:{r.get('relationship_type', '')}",
                        f"Subtype:{r.get('relationship_subtype', '')}",
                        f"Strength:{r.get('strength', '')}",
                        f"Formality:{r.get('relationship_formality', '')}",
                        f"CollabPotential:{r.get('collaboration_potential', '')}",
                        f"ConflictPotential:{r.get('conflict_potential', '')}",
                    ]
                )
            )
        rel_target_block = " || ".join(rel_target_chunks) if rel_target_chunks else ""

        # Themes, with their own related pain points and challenges
        theme_chunks = []
        for t in s.get("related_themes", []):
            t_pp = "; ".join(
                f"{pp.get('id', '')}:{pp.get('label', '')}"
                for pp in t.get("related_pain_points", [])
            )
            t_challenges = "; ".join(t.get("potential_challenges", []))
            theme_chunks.append(
                " | ".join(
                    [
                        f"ThemeID:{t.get('theme_id', '')}",
                        f"ThemeName:{t.get('theme_name', '')}",
                        f"Description:{t.get('description', '')}",
                        f"Prevalence:{t.get('prevalence', '')}",
                        f"RelatedPainPoints:{t_pp}",
                        f"PotentialChallenges:{t_challenges}",
                    ]
                )
            )
        themes_block = " || ".join(theme_chunks) if theme_chunks else ""

        # Theme clusters
        cluster_chunks = []
        for c in s.get("related_theme_clusters", []):
            cluster_chunks.append(
                " | ".join(
                    [
                        f"ClusterName:{c.get('cluster_name', '')}",
                        f"ClusterDescription:{c.get('cluster_description', '')}",
                        f"MatchingThemes:{', '.join(c.get('matching_themes', []))}",
                    ]
                )
            )
        clusters_block = " || ".join(cluster_chunks) if cluster_chunks else ""

        parts = [core]
        if pains_block:
            parts.append(f"PainPoints:[{pains_block}]")
        if rel_source_block:
            parts.append(f"RelationshipsSource:[{rel_source_block}]")
        if rel_target_block:
            parts.append(f"RelationshipsTarget:[{rel_target_block}]")
        if themes_block:
            parts.append(f"Themes:[{themes_block}]")
        if clusters_block:
            parts.append(f"ThemeClusters:[{clusters_block}]")

        summaries.append(" ||| ".join(parts))

    return summaries


def normalize_key(value: str) -> str:
    return str(value).strip().strip("\"'").lower()


def infer_cluster_count(assignments: List[Dict[str, Any]], key: str) -> int:
    return len(
        {
            assignment.get(key)
            for assignment in assignments
            if isinstance(assignment.get(key), int) and assignment.get(key) >= 0
        }
    )


def enrich_stakeholders_with_assignments(
    stakeholders: List[Dict[str, Any]], assignments: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Map LLM assignments back to flattened stakeholder records."""
    assignment_by_id = {}
    assignment_by_name = {}

    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue

        stakeholder_id = normalize_key(assignment.get("stakeholder_id", ""))
        stakeholder_name = normalize_key(assignment.get("stakeholder", ""))

        if stakeholder_id:
            assignment_by_id[stakeholder_id] = assignment
        if stakeholder_name:
            assignment_by_name[stakeholder_name] = assignment

    enriched_records = []
    for stakeholder in stakeholders:
        assignment = assignment_by_id.get(
            normalize_key(stakeholder["stakeholder_id"])
        ) or assignment_by_name.get(normalize_key(stakeholder["stakeholder_name"]))

        if not assignment:
            assignment = {
                "level1_cluster_id": -1,
                "level1_cluster_label": "Unassigned",
                "level1_reasoning": "Not assigned by LLM",
                "level2_cluster_id": -1,
                "level2_cluster_label": "Unassigned",
                "level2_reasoning": "Not assigned by LLM",
            }

        enriched_records.append(
            {
                **stakeholder,
                "level1_cluster_id": assignment.get("level1_cluster_id", -1),
                "level1_cluster_label": assignment.get(
                    "level1_cluster_label", "Unassigned"
                ),
                "level1_reasoning": assignment.get("level1_reasoning", ""),
                "level2_cluster_id": assignment.get("level2_cluster_id", -1),
                "level2_cluster_label": assignment.get(
                    "level2_cluster_label", "Unassigned"
                ),
                "level2_reasoning": assignment.get("level2_reasoning", ""),
            }
        )

    return enriched_records


async def assign_clusters_single_step(
    stakeholders: List[Dict[str, Any]], config: ClusteringConfig
) -> tuple[List[Dict[str, Any]], int, int]:
    """One LLM call to produce both Level 1 and Level 2 clustering."""
    logger.info("Single-step clustering: %s stakeholders", len(stakeholders))

    stakeholder_summaries = build_stakeholder_summaries(stakeholders)
    prompt_text = f"""INTELLIGENT TWO-LEVEL STAKEHOLDER CLUSTERING

OBJECTIVE:
Perform a mutually exclusive, collectively exhaustive (MECE) clustering of the provided stakeholders.
Analyze the full stakeholder set once and produce both:
- Level 1: Create fine-grained stakeholder clusters.
- Level 2: Group those Level 1 clusters into higher-level macro-domains.
SAME cluster_id MUST have SAME cluster_label

STAKEHOLDERS SUMMARY:
{chr(10).join(stakeholder_summaries)}

RULES:
1. Level 1 clustering:
   - Review all summaries and determine the natural number of Level 1 clusters based purely on data.
   - Every stakeholder MUST be assigned to exactly one Level 1 cluster.
   - Use cluster_id integers starting at 0, contiguous with no gaps.
   - Provide a short, meaningful cluster_label (1–3 words) for each cluster.
2. Level 2 clustering:
   - Look at the Level 1 clusters you just defined and decide a natural number of Level 2 super-clusters (macro-domains).
   - Assign each Level 1 cluster label to EXACTLY ONE Level 2 super-cluster. That is, SAME level1_cluster_id MUST HAVE SAME level2_cluster_id EVERYWHERE.
   - Use super_cluster_id integers starting at 0, contiguous with no gaps.
   - Provide a short super_cluster_label (2–4 words) describing the macro-domain.
3. Output:
   - JSON only.
   - Must strictly follow the provided JSON schema.
   - Be mutually exclusive and collectively exhaustive at both levels.

"""

    initial_state = InputState(
        topic=prompt_text,
        extraction_schema=SINGLE_STEP_RESPONSE_SCHEMA,
    )
    llm_config = Configuration(
        model=config.model,
        prompt="Execute stakeholder clustering:\n{topic}\n\nSchema: {schema}\n\nJSON ONLY - VALID JSON REQUIRED.",
        max_loops=config.max_loops,
        temperature=0.1,
    ).__dict__

    final_state = await llm_invoke(initial_state, llm_config)
    raw_response = final_state.get("answer", "{}")
    response_data = parse_json_response(raw_response)

    if isinstance(response_data, dict):
        assignments = response_data.get("assignments", [])
        n_level1_clusters = response_data.get(
            "n_level1_clusters",
            infer_cluster_count(assignments, "level1_cluster_id"),
        )
        n_level2_clusters = response_data.get(
            "n_level2_clusters",
            infer_cluster_count(assignments, "level2_cluster_id"),
        )
    elif isinstance(response_data, list):
        assignments = [item for item in response_data if isinstance(item, dict)]
        n_level1_clusters = infer_cluster_count(assignments, "level1_cluster_id")
        n_level2_clusters = infer_cluster_count(assignments, "level2_cluster_id")
    else:
        assignments = []
        n_level1_clusters = 0
        n_level2_clusters = 0

    logger.info(
        "Parsed clustering response: level1=%s, level2=%s, assignments=%s",
        n_level1_clusters,
        n_level2_clusters,
        len(assignments),
    )

    enriched_records = enrich_stakeholders_with_assignments(stakeholders, assignments)
    return enriched_records, n_level1_clusters, n_level2_clusters


async def assign_stakeholder_clusters(
    ecosystem_data: Dict[str, Any], config: ClusteringConfig
) -> List[Dict[str, Any]]:
    """Run the single-step clustering pipeline."""
    logger.info("=== STARTING SINGLE-STEP CLUSTERING PIPELINE ===")
    stakeholder_records = flatten_ecosystem_to_stakeholder_records(ecosystem_data)
    logger.info("Flattened: %s stakeholders", len(stakeholder_records))

    final_results, level1_count, level2_count = await assign_clusters_single_step(
        stakeholder_records, config
    )

    logger.info(
        "COMPLETE: L1=%s clusters -> L2=%s super-clusters",
        level1_count,
        level2_count,
    )
    return final_results


async def main():
    parser = argparse.ArgumentParser(
        description="Single-step adaptive stakeholder clustering"
    )
    parser.add_argument("--input", "-i", required=True, help="Ecosystem JSON file")
    parser.add_argument("--output-dir", "-o", required=True, help="Output directory")
    args = parser.parse_args()

    try:
        with open(args.input, encoding="utf-8") as input_file:
            input_data = json.load(input_file)
    except Exception as exc:
        logger.error("Input error: %s", exc)
        return

    config = ClusteringConfig(output_dir=args.output_dir)
    clustering_start_time = time.perf_counter()
    clustered = await assign_stakeholder_clusters(input_data, config)
    logger.info(
        "Clustering step completed in %.2f seconds",
        time.perf_counter() - clustering_start_time,
    )

    input_filename = Path(args.input).name
    output_filename = input_filename.replace(".json", "_single_step_clusters.json")
    save_output(clustered, output_filename, args.output_dir)

    summary_df = pd.DataFrame(clustered)[
        [
            "stakeholder_name",
            "level1_cluster_id",
            "level1_cluster_label",
            "level2_cluster_id",
            "level2_cluster_label",
        ]
    ]

    total_stakeholders = len(clustered)
    level1_clusters = len(
        {
            record["level1_cluster_id"]
            for record in clustered
            if record["level1_cluster_id"] >= 0
        }
    )
    level2_clusters = len(
        {
            record["level2_cluster_id"]
            for record in clustered
            if record["level2_cluster_id"] >= 0
        }
    )

    logger.info(
        f"""
     CLUSTERING SUMMARY
    ===================
    Total Stakeholders: {total_stakeholders}
    Level 1 Clusters:   {level1_clusters}
    Level 2 Clusters:   {level2_clusters}

    CLUSTER BREAKDOWN:
    {summary_df.groupby(["level2_cluster_label", "level1_cluster_label"]).size().sort_index().to_string()}

    PREVIEW:
    {summary_df.head(10).to_string(index=False)}
    """
    )

    summary_df.to_csv(
        Path(args.output_dir) / "cluster_summary_single_step.csv", index=False
    )
    logger.info("Saved cluster_summary_single_step.csv")


if __name__ == "__main__":
    import pandas as pd

    asyncio.run(main())
