"""数据质量评估 - Batch 结果解析服务"""
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {
    "perception_granularity": 1.0,
    "professional_knowledge": 2.0,
    "instruction_difficulty": 1.5,
    "thinking_score": 2.0,
    "thinking_worthiness": 1.0,
}


def compute_total_score(scores: dict, weights: Optional[dict] = None) -> float:
    """Compute weighted total score from dimension scores."""
    w = weights or DEFAULT_WEIGHTS
    tn = scores.get("thinking_needed", 0)
    tq = scores.get("thinking_quality", 0)
    tw = scores.get("thinking_worthiness", 0)

    if tn != 1:
        tq = 0
        tw = 0
    elif tq != 0:
        tw = 0

    thinking_score = tn * tq
    return (
        scores.get("perception_granularity", 0) * w.get("perception_granularity", 1.0)
        + scores.get("professional_knowledge", 0) * w.get("professional_knowledge", 2.0)
        + scores.get("instruction_difficulty", 0) * w.get("instruction_difficulty", 1.5)
        + thinking_score * w.get("thinking_score", 2.0)
        + tw * w.get("thinking_worthiness", 1.0)
    )


def get_quality_level(modality: str, perception: str, total_score: float, thresholds: dict) -> str:
    """Determine quality level from thresholds."""
    key = f"{modality}|{perception}"
    group = thresholds.get(key, thresholds.get("_default", {}))
    medium_low = group.get("medium", [3, 7])[0]
    high_low = group.get("high", [7, 15])[0]

    if total_score < medium_low:
        return "low"
    elif total_score < high_low:
        return "medium"
    return "high"


def parse_batch_results(
    jsonl_content: str,
    scoring_weights: Optional[dict] = None,
    quality_thresholds: Optional[dict] = None,
) -> Dict[str, Any]:
    """Parse Batch API output JSONL and compute statistics.

    Returns:
        {
            "results": [list of per-sample results],
            "summary": {
                "total": N,
                "passed": N,
                "error_filtered": N,
                "api_errors": N,
                "quality_dist": {"high": N, "medium": N, "low": N},
                "modality_dist": {"静态视觉": N, ...},
                "perception_dist": {"物体识别": N, ...},
                "avg_scores": {"perception_granularity": X, ...},
                "coverage_matrix": {"静态视觉": {"物体识别": N, ...}, ...},
            },
            "token_usage": {"input_tokens": N, "output_tokens": N},
        }
    """
    thresholds = quality_thresholds or {"_default": {"low": [0, 4], "medium": [4, 8], "high": [8, 20]}}
    weights = scoring_weights or DEFAULT_WEIGHTS

    results = []
    passed = 0
    error_filtered = 0
    api_errors = 0
    quality_dist = {"high": 0, "medium": 0, "low": 0}
    modality_dist: Dict[str, int] = {}
    perception_dist: Dict[str, int] = {}
    coverage_matrix: Dict[str, Dict[str, int]] = {}
    score_sums: Dict[str, float] = {}
    score_counts = 0
    total_input_tokens = 0
    total_output_tokens = 0
    score_dist_bins = {"0-5": 0, "5-10": 0, "10-15": 0, "15-20": 0, "20-25": 0, "25+": 0}
    thinking_stats = {"not_needed": 0, "high": 0, "low": 0, "needed_missing": 0}
    error_type_dist: Dict[str, int] = {}
    group_quality: Dict[str, Dict[str, int]] = {}  # "modality|perception" -> {"high":N, "medium":N, "low":N}

    score_dims = [
        "perception_granularity", "professional_knowledge",
        "instruction_difficulty", "thinking_score", "thinking_worthiness",
    ]

    for line in jsonl_content.strip().split("\n"):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            api_errors += 1
            continue

        custom_id = record.get("custom_id", "")
        resp = record.get("response", {})
        status_code = resp.get("status_code", 0)

        # Token usage
        body = resp.get("body", {})
        usage = body.get("usage", {})
        total_input_tokens += usage.get("prompt_tokens", 0)
        total_output_tokens += usage.get("completion_tokens", 0)

        if status_code != 200:
            api_errors += 1
            results.append({"custom_id": custom_id, "status": "api_error", "error": str(body.get("error", ""))})
            logger.warning("Batch record %s: API error status_code=%d, body=%s", custom_id, status_code, str(body)[:500])
            continue

        # Extract tool call result
        choices = body.get("choices", [])
        if not choices:
            api_errors += 1
            results.append({"custom_id": custom_id, "status": "api_error", "error": "No choices in response"})
            logger.warning("Batch record %s: No choices in response body", custom_id)
            continue

        message = choices[0].get("message", {})
        tool_calls = message.get("tool_calls", [])
        if not tool_calls:
            content = message.get("content", "")
            api_errors += 1
            results.append({
                "custom_id": custom_id,
                "status": "api_error",
                "error": "No tool_calls in response",
                "model_response": content[:1000] if content else "",
            })
            logger.warning("Batch record %s: No tool_calls, model returned text: %s", custom_id, content[:300])
            continue

        try:
            args = json.loads(tool_calls[0].get("function", {}).get("arguments", "{}"))
        except json.JSONDecodeError as e:
            raw_args = tool_calls[0].get("function", {}).get("arguments", "")
            api_errors += 1
            results.append({
                "custom_id": custom_id,
                "status": "parse_error",
                "error": f"Failed to parse tool_calls arguments: {e}",
                "raw_arguments": raw_args[:1000] if raw_args else "",
            })
            logger.warning("Batch record %s: JSON parse error in arguments: %s", custom_id, raw_args[:300])
            continue

        # Check layer 1
        if not args.get("layer1_pass", True):
            error_filtered += 1
            et = args.get("error_type", "unknown")
            error_type_dist[et] = error_type_dist.get(et, 0) + 1
            results.append({
                "custom_id": custom_id,
                "status": "error_filtered",
                "layer1_pass": False,
                "error_type": args.get("error_type"),
                "error_reason": args.get("error_reason"),
            })
            continue

        # Passed — extract scores
        passed += 1
        modality = args.get("modality", "")
        perception = args.get("perception", "")

        tn = args.get("thinking_needed", 0)
        tq = args.get("thinking_quality", 0)
        tw = args.get("thinking_worthiness", 0)
        if tn != 1:
            tq = 0
            tw = 0
        elif tq != 0:
            tw = 0

        scores = {
            "perception_granularity": args.get("perception_granularity", 0),
            "professional_knowledge": args.get("professional_knowledge", 0),
            "instruction_difficulty": args.get("instruction_difficulty", 0),
            "external_knowledge_needed": args.get("external_knowledge_needed", False),
            "thinking_needed": tn,
            "thinking_quality": tq,
            "thinking_score": tn * tq,
            "thinking_worthiness": tw,
        }
        total_score = compute_total_score(scores, weights)
        scores["total_score"] = total_score
        quality_level = get_quality_level(modality, perception, total_score, thresholds)

        quality_dist[quality_level] = quality_dist.get(quality_level, 0) + 1
        modality_dist[modality] = modality_dist.get(modality, 0) + 1
        perception_dist[perception] = perception_dist.get(perception, 0) + 1

        coverage_matrix.setdefault(modality, {})
        coverage_matrix[modality][perception] = coverage_matrix[modality].get(perception, 0) + 1

        # Per-group quality distribution
        group_key = f"{modality}|{perception}"
        if group_key not in group_quality:
            group_quality[group_key] = {"high": 0, "medium": 0, "low": 0}
        group_quality[group_key][quality_level] += 1

        for dim in score_dims:
            score_sums[dim] = score_sums.get(dim, 0) + scores.get(dim, 0)
        score_counts += 1

        # Score distribution bins
        if total_score < 5:
            score_dist_bins["0-5"] += 1
        elif total_score < 10:
            score_dist_bins["5-10"] += 1
        elif total_score < 15:
            score_dist_bins["10-15"] += 1
        elif total_score < 20:
            score_dist_bins["15-20"] += 1
        elif total_score < 25:
            score_dist_bins["20-25"] += 1
        else:
            score_dist_bins["25+"] += 1

        # Thinking stats
        if tn == 0:
            thinking_stats["not_needed"] += 1
        elif tq >= 3:
            thinking_stats["high"] += 1
        elif tq >= 1:
            thinking_stats["low"] += 1
        else:
            thinking_stats["needed_missing"] += 1

        results.append({
            "custom_id": custom_id,
            "status": "passed",
            "layer1_pass": True,
            "modality": modality,
            "perception": perception,
            "quality_scores": scores,
            "quality_level": quality_level,
            "total_score": total_score,
        })

    # Compute averages
    avg_scores = {}
    if score_counts > 0:
        for dim in score_dims:
            avg_scores[dim] = round(score_sums.get(dim, 0) / score_counts, 2)

    total = passed + error_filtered + api_errors
    summary = {
        "total": total,
        "passed": passed,
        "error_filtered": error_filtered,
        "api_errors": api_errors,
        "quality_dist": quality_dist,
        "modality_dist": modality_dist,
        "perception_dist": perception_dist,
        "avg_scores": avg_scores,
        "coverage_matrix": coverage_matrix,
        "score_dist": score_dist_bins,
        "thinking_stats": thinking_stats,
        "error_type_dist": error_type_dist,
        "group_quality": group_quality,
    }

    return {
        "results": results,
        "summary": summary,
        "token_usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        },
    }


# ── Generic parser for custom tool schemas ────────────────────────────────────

LEGACY_FIELDS = {"layer1_pass", "modality", "perception", "perception_granularity"}


def _get_properties(tool_schema) -> dict:
    """Extract properties from tool schema (handles various formats)."""
    if isinstance(tool_schema, list) and tool_schema:
        return _get_properties(tool_schema[0])
    if not isinstance(tool_schema, dict):
        return {}
    if "properties" in tool_schema:
        return tool_schema["properties"]
    if "input_schema" in tool_schema:
        return tool_schema["input_schema"].get("properties", {})
    if "function" in tool_schema:
        return tool_schema["function"].get("parameters", {}).get("properties", {})
    return {}


def _is_legacy_schema(tool_schema) -> bool:
    if not tool_schema:
        return True
    props = _get_properties(tool_schema)
    return LEGACY_FIELDS.issubset(props.keys())


def _classify_field(prop: dict) -> dict:
    ftype = prop.get("type", "string")
    if ftype == "boolean":
        return {"type": "boolean"}
    if ftype in ("integer", "number"):
        return {"type": "integer", "min": prop.get("minimum", 0), "max": prop.get("maximum"), "enum": prop.get("enum")}
    if ftype == "string" and prop.get("enum"):
        return {"type": "enum", "values": prop["enum"]}
    if ftype == "object":
        # Object with nested score/reason structure (e.g. quality evaluation dimensions)
        inner_props = prop.get("properties", {})
        if "score" in inner_props:
            score_prop = inner_props["score"]
            return {
                "type": "scored_object",
                "min": score_prop.get("minimum", 1),
                "max": score_prop.get("maximum", 5),
            }
        return {"type": "object"}
    return {"type": "string"}


def parse_batch_results_generic(jsonl_content: str, tool_schema: dict) -> Dict[str, Any]:
    """Parse batch results dynamically based on tool schema properties."""
    props = _get_properties(tool_schema)
    field_defs = {name: _classify_field(prop) for name, prop in props.items()}

    # Init stats per field
    field_stats: Dict[str, dict] = {}
    for name, fd in field_defs.items():
        if fd["type"] == "boolean":
            field_stats[name] = {"type": "boolean", "distribution": {"true": 0, "false": 0}}
        elif fd["type"] == "enum":
            field_stats[name] = {"type": "enum", "distribution": {v: 0 for v in fd.get("values", [])}}
        elif fd["type"] == "integer":
            dist = {}
            if fd.get("enum"):
                dist = {str(v): 0 for v in fd["enum"]}
            elif fd.get("max") is not None:
                dist = {str(i): 0 for i in range(fd.get("min", 0), fd["max"] + 1)}
            field_stats[name] = {"type": "integer", "min": fd.get("min", 0), "max": fd.get("max"), "sum": 0, "count": 0, "avg": 0, "distribution": dist}
        elif fd["type"] == "scored_object":
            lo, hi = fd.get("min", 1), fd.get("max", 5)
            field_stats[name] = {
                "type": "scored_object",
                "min": lo, "max": hi,
                "sum": 0, "count": 0, "avg": 0,
                "distribution": {str(i): 0 for i in range(lo, hi + 1)},
            }

    # Identify the "overall score" field for quality distribution
    overall_score_field = None
    for name, fd in field_defs.items():
        if name == "overall_score" and fd["type"] in ("integer", "scored_object"):
            overall_score_field = name
            break
    # Identify enum fields for group_quality cross-tabulation
    enum_fields = [name for name, fd in field_defs.items() if fd["type"] == "enum"]

    results = []
    passed = 0
    api_errors = 0
    total_input_tokens = 0
    total_output_tokens = 0
    tool_name = ""
    # Cross-tabulation accumulators
    quality_dist = {"high": 0, "medium": 0, "low": 0}
    # group_quality: {enum_field_name: {enum_value: {"high": N, "medium": N, "low": N}}}
    group_quality: Dict[str, Dict[str, Dict[str, int]]] = {ef: {} for ef in enum_fields}

    # Thinking stats (auto-detect thinking_needed + thinking_quality fields)
    thinking_needed_field = None
    thinking_quality_field = None
    for name, fd in field_defs.items():
        if name == "thinking_needed" and fd["type"] == "boolean":
            thinking_needed_field = name
        elif name == "thinking_quality" and fd["type"] == "integer":
            thinking_quality_field = name
    thinking_stats: Dict[str, int] = (
        {"not_needed": 0, "high": 0, "low": 0, "needed_missing": 0}
        if thinking_needed_field and thinking_quality_field
        else {}
    )

    for line in jsonl_content.strip().split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            api_errors += 1
            continue

        custom_id = record.get("custom_id", "")
        resp = record.get("response", {})
        body = resp.get("body", {})
        usage = body.get("usage", {})
        total_input_tokens += usage.get("prompt_tokens", 0)
        total_output_tokens += usage.get("completion_tokens", 0)

        if resp.get("status_code", 0) != 200:
            api_errors += 1
            results.append({"custom_id": custom_id, "status": "api_error"})
            continue

        choices = body.get("choices", [])
        if not choices:
            api_errors += 1
            continue

        message = choices[0].get("message", {})
        tool_calls = message.get("tool_calls", [])

        if not tool_calls:
            passed += 1
            results.append({"custom_id": custom_id, "status": "passed", "content": message.get("content", "")})
            continue

        tc = tool_calls[0]
        if not tool_name:
            tool_name = tc.get("function", {}).get("name", "")

        try:
            args = json.loads(tc.get("function", {}).get("arguments", "{}"))
        except json.JSONDecodeError:
            api_errors += 1
            continue

        passed += 1
        results.append({"custom_id": custom_id, "status": "passed", "fields": args})

        # Update stats
        for name, fd in field_defs.items():
            val = args.get(name)
            if val is None:
                continue
            stat = field_stats.get(name)
            if not stat:
                continue
            if fd["type"] == "boolean":
                stat["distribution"]["true" if val else "false"] += 1
            elif fd["type"] == "enum":
                stat["distribution"][str(val)] = stat["distribution"].get(str(val), 0) + 1
            elif fd["type"] == "integer":
                try:
                    v = int(val)
                    stat["sum"] += v
                    stat["count"] += 1
                    stat["avg"] = round(stat["sum"] / stat["count"], 2)
                    stat["distribution"][str(v)] = stat["distribution"].get(str(v), 0) + 1
                except (ValueError, TypeError):
                    pass
            elif fd["type"] == "scored_object" and isinstance(val, dict):
                try:
                    v = int(val.get("score", 0))
                    stat["sum"] += v
                    stat["count"] += 1
                    stat["avg"] = round(stat["sum"] / stat["count"], 2)
                    stat["distribution"][str(v)] = stat["distribution"].get(str(v), 0) + 1
                except (ValueError, TypeError):
                    pass

        # -- Cross-field statistics --
        # Quality level from overall_score
        if overall_score_field:
            os_val = args.get(overall_score_field)
            if os_val is not None:
                os_score = None
                if field_defs[overall_score_field]["type"] == "scored_object" and isinstance(os_val, dict):
                    try:
                        os_score = int(os_val.get("score", 0))
                    except (ValueError, TypeError):
                        pass
                elif field_defs[overall_score_field]["type"] == "integer":
                    try:
                        os_score = int(os_val)
                    except (ValueError, TypeError):
                        pass
                if os_score is not None:
                    os_max = field_defs[overall_score_field].get("max", 5) or 5
                    high_thresh = os_max * 0.8   # e.g. 4 for max=5
                    med_thresh = os_max * 0.6    # e.g. 3 for max=5
                    if os_score >= high_thresh:
                        ql = "high"
                    elif os_score >= med_thresh:
                        ql = "medium"
                    else:
                        ql = "low"
                    quality_dist[ql] += 1
                    for ef in enum_fields:
                        ev = args.get(ef)
                        if ev is not None:
                            ev_str = str(ev)
                            if ev_str not in group_quality[ef]:
                                group_quality[ef][ev_str] = {"high": 0, "medium": 0, "low": 0}
                            group_quality[ef][ev_str][ql] += 1

        # Thinking stats
        if thinking_stats and thinking_needed_field and thinking_quality_field:
            tn = args.get(thinking_needed_field, False)
            try:
                tq = int(args.get(thinking_quality_field, 0))
            except (ValueError, TypeError):
                tq = 0
            if not tn:
                thinking_stats["not_needed"] += 1
            elif tq >= 3:
                thinking_stats["high"] += 1
            elif tq >= 1:
                thinking_stats["low"] += 1
            else:
                thinking_stats["needed_missing"] += 1

    summary_dict: Dict[str, Any] = {
        "total": passed + api_errors,
        "passed": passed,
        "api_errors": api_errors,
        "schema_mode": "generic",
        "tool_name": tool_name,
        "field_stats": field_stats,
    }
    if overall_score_field:
        summary_dict["quality_dist"] = quality_dist
    if any(group_quality.values()):
        summary_dict["group_quality"] = group_quality
    if thinking_stats:
        summary_dict["thinking_stats"] = thinking_stats

    return {
        "results": results,
        "summary": summary_dict,
        "token_usage": {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
    }


def parse_batch_results_auto(jsonl_content: str, tool_schema=None) -> Dict[str, Any]:
    """Auto-select legacy or generic parser based on tool schema."""
    if _is_legacy_schema(tool_schema):
        return parse_batch_results(jsonl_content)
    return parse_batch_results_generic(jsonl_content, tool_schema)
