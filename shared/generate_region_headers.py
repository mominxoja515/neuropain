#!/usr/bin/env python3
"""
Generate synchronized C++20 and TypeScript region definitions and metric schema validators
from `shared/face_regions.json` and `shared/metric_schema.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGIONS_JSON = ROOT / "shared" / "face_regions.json"
METRIC_SCHEMA_JSON = ROOT / "shared" / "metric_schema.json"

CPP_OUT = ROOT / "backend_cpp" / "include" / "face_regions_generated.hpp"
TS_OUT = ROOT / "frontend" / "lib" / "faceRegionsGenerated.ts"


def generate() -> None:
    regions_doc = json.loads(REGIONS_JSON.read_text(encoding="utf-8"))
    schema_doc = json.loads(METRIC_SCHEMA_JSON.read_text(encoding="utf-8"))

    regions = regions_doc["regions"]
    quality_flags = schema_doc["properties"]["quality_flags"]["items"]["enum"]
    sources = schema_doc["properties"]["source"]["enum"]

    # 1. Generate C++20 Header
    cpp_lines = [
        "// AUTO-GENERATED from shared/face_regions.json and shared/metric_schema.json",
        "// Do not edit manually; run `python3 shared/generate_region_headers.py`.",
        "#pragma once",
        "",
        "#include \"json.hpp\"",
        "",
        "#include <algorithm>",
        "#include <array>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string>",
        "#include <vector>",
        "",
        "namespace neuropain {",
        "",
        f"inline constexpr const char* kFaceRegionsVersion = \"{regions_doc['version']}\";",
        f"inline constexpr const char* kMetricSchemaVersion = \"{schema_doc['version']}\";",
        f"inline constexpr size_t kFaceRegionCount = {len(regions)};",
        "",
        "struct FaceRegionSpec {",
        "    const char* id;",
        "    const char* label;",
        "    bool rppg_enabled;",
        "    bool color_enabled;",
        "    const uint16_t* landmarks;",
        "    size_t landmark_count;",
        "    float bfm_min_x;",
        "    float bfm_min_y;",
        "    float bfm_max_x;",
        "    float bfm_max_y;",
        "    float offset_below_chin_ratio;",
        "};",
        "",
    ]

    for r in regions:
        arr_name = f"kRegionLandmarks_{r['id']}"
        idxs = ", ".join(str(int(x)) for x in r["landmarks"])
        cpp_lines.append(f"inline constexpr uint16_t {arr_name}[] = {{{idxs}}};")

    cpp_lines.append("")
    cpp_lines.append("inline constexpr FaceRegionSpec kFaceRegions[kFaceRegionCount] = {")
    for r in regions:
        b = r["bfm3dmmBoundsNorm"]
        cpp_lines.append(
            f"    {{\"{r['id']}\", \"{r['label']}\", "
            f"{'true' if r['rppgEnabled'] else 'false'}, "
            f"{'true' if r['colorEnabled'] else 'false'}, "
            f"kRegionLandmarks_{r['id']}, {len(r['landmarks'])}, "
            f"{b[0]}f, {b[1]}f, {b[2]}f, {b[3]}f, {r['offsetBelowChinRatio']}f}},"
        )
    cpp_lines.append("};")
    cpp_lines.append("")

    # Allowed quality flags + validator
    flags_init = ", ".join(f'"{f}"' for f in quality_flags)
    sources_init = ", ".join(f'"{s}"' for s in sources)
    cpp_lines.extend([
        f"inline constexpr std::array<const char*, {len(quality_flags)}> kAllowedQualityFlags = {{{flags_init}}};",
        f"inline constexpr std::array<const char*, {len(sources)}> kAllowedMetricSources = {{{sources_init}}};",
        "",
        "inline bool is_allowed_quality_flag(const std::string& flag) {",
        "    for (const char* f : kAllowedQualityFlags) {",
        "        if (flag == f) return true;",
        "    }",
        "    return false;",
        "}",
        "",
        "inline Json make_metric_envelope(",
        "    const std::string& metric,",
        "    double value,",
        "    bool has_value,",
        "    const std::string& unit,",
        "    double timestamp_ms,",
        "    double confidence,",
        "    const std::vector<std::string>& quality_flags,",
        "    const std::string& source = \"cpp20_engine\",",
        "    bool has_delta = false,",
        "    double delta_from_baseline = 0.0,",
        "    const std::string& region = \"\",",
        "    const std::string& baseline_profile_id = \"\"",
        ") {",
        "    Json m = Json::object();",
        "    m[\"metric\"] = metric;",
        "    m[\"value\"] = (has_value && std::isfinite(value)) ? Json(std::round(value * 1000.0) / 1000.0) : Json(nullptr);",
        "    m[\"delta_from_baseline\"] = (has_delta && std::isfinite(delta_from_baseline)) ? Json(std::round(delta_from_baseline * 1000.0) / 1000.0) : Json(nullptr);",
        "    m[\"unit\"] = unit;",
        "    m[\"timestamp_ms\"] = std::max(0.0, std::round(timestamp_ms * 100.0) / 100.0);",
        "    m[\"confidence\"] = std::round(std::clamp(confidence, 0.0, 1.0) * 1000.0) / 1000.0;",
        "    Json flags = Json::array();",
        "    for (const auto& f : quality_flags) {",
        "        if (is_allowed_quality_flag(f)) flags.push_back(f);",
        "    }",
        "    m[\"quality_flags\"] = std::move(flags);",
        "    m[\"source\"] = (source == \"offline_fallback\") ? \"offline_fallback\" : \"cpp20_engine\";",
        "    m[\"region\"] = region.empty() ? Json(nullptr) : Json(region);",
        "    m[\"baseline_profile_id\"] = baseline_profile_id.empty() ? Json(nullptr) : Json(baseline_profile_id);",
        "    return m;",
        "}",
        "",
        "inline bool validate_metric_envelope(const Json& m, std::string* err = nullptr) {",
        "    auto fail = [&](const char* msg) { if (err) *err = msg; return false; };",
        "    if (!m.is_object()) return fail(\"metric envelope must be an object\");",
        "    if (m.get_string(\"metric\", \"\").empty()) return fail(\"missing metric name\");",
        "    if (!m.contains(\"value\")) return fail(\"missing value field\");",
        "    const auto& val = m.at_or_null(\"value\");",
        "    if (!val.is_null() && !val.is_number()) return fail(\"value must be number or null\");",
        "    if (!m.contains(\"unit\") || !m.at_or_null(\"unit\").is_string()) return fail(\"missing unit\");",
        "    if (!m.contains(\"timestamp_ms\") || !m.at_or_null(\"timestamp_ms\").is_number()) return fail(\"missing timestamp_ms\");",
        "    if (m.get_double(\"timestamp_ms\", -1.0) < 0.0) return fail(\"timestamp_ms must be >= 0\");",
        "    if (!m.contains(\"confidence\") || !m.at_or_null(\"confidence\").is_number()) return fail(\"missing confidence\");",
        "    double conf = m.get_double(\"confidence\", -1.0);",
        "    if (conf < 0.0 || conf > 1.0) return fail(\"confidence must be in [0, 1]\");",
        "    if (!m.contains(\"quality_flags\") || !m.at_or_null(\"quality_flags\").is_array()) return fail(\"missing quality_flags array\");",
        "    for (const auto& f : m.at_or_null(\"quality_flags\").as_array()) {",
        "        if (!f.is_string() || !is_allowed_quality_flag(f.as_string())) return fail(\"unknown quality_flag\");",
        "    }",
        "    std::string src = m.get_string(\"source\", \"\");",
        "    bool src_ok = false;",
        "    for (const char* s : kAllowedMetricSources) if (src == s) src_ok = true;",
        "    if (!src_ok) return fail(\"invalid metric source\");",
        "    return true;",
        "}",
        "",
        "} // namespace neuropain",
        "",
    ])

    CPP_OUT.write_text("\n".join(cpp_lines), encoding="utf-8")

    # 2. Generate TypeScript Module
    ts_flags_union = " | ".join(f"'{f}'" for f in quality_flags)
    ts_sources_union = " | ".join(f"'{s}'" for s in sources)
    ts_region_ids = " | ".join(f"'{r['id']}'" for r in regions)
    ts_lines = [
        "// AUTO-GENERATED from shared/face_regions.json and shared/metric_schema.json",
        "// Do not edit manually; run `python3 shared/generate_region_headers.py`.",
        "",
        f"export const FACE_REGIONS_VERSION = '{regions_doc['version']}' as const;",
        f"export const METRIC_SCHEMA_VERSION = '{schema_doc['version']}' as const;",
        "",
        f"export type FaceRegionId = {ts_region_ids};",
        f"export type MetricQualityFlag = {ts_flags_union};",
        f"export type MetricSource = {ts_sources_union};",
        "",
        "export interface SharedFaceRegionSpec {",
        "  readonly id: FaceRegionId;",
        "  readonly label: string;",
        "  readonly rppgEnabled: boolean;",
        "  readonly colorEnabled: boolean;",
        "  readonly landmarks: readonly number[];",
        "  readonly bfm3dmmBoundsNorm: readonly [number, number, number, number];",
        "  readonly offsetBelowChinRatio: number;",
        "}",
        "",
        "export interface MetricEnvelope {",
        "  metric: string;",
        "  value: number | null;",
        "  delta_from_baseline?: number | null;",
        "  unit: string;",
        "  timestamp_ms: number;",
        "  confidence: number;",
        "  quality_flags: MetricQualityFlag[];",
        "  source: MetricSource;",
        "  region?: FaceRegionId | string | null;",
        "  baseline_profile_id?: string | null;",
        "}",
        "",
        f"export const ALLOWED_QUALITY_FLAGS: ReadonlySet<string> = new Set([{', '.join(repr(f) for f in quality_flags)}]);",
        f"export const ALLOWED_METRIC_SOURCES: ReadonlySet<string> = new Set([{', '.join(repr(s) for s in sources)}]);",
        "",
        "export const SHARED_FACE_REGIONS: readonly SharedFaceRegionSpec[] = "
        + json.dumps(regions, indent=2)
        + " as const;",
        "",
        "export const SHARED_FACE_REGIONS_MAP: Record<FaceRegionId, SharedFaceRegionSpec> = Object.fromEntries(",
        "  SHARED_FACE_REGIONS.map((r) => [r.id, r])",
        ") as Record<FaceRegionId, SharedFaceRegionSpec>;",
        "",
        "export function validateMetricEnvelope(input: unknown): { ok: boolean; error?: string } {",
        "  if (!input || typeof input !== 'object') return { ok: false, error: 'Envelope must be an object' };",
        "  const m = input as Record<string, unknown>;",
        "  if (typeof m.metric !== 'string' || m.metric.length === 0) return { ok: false, error: 'Missing metric name' };",
        "  if (m.value !== null && (typeof m.value !== 'number' || !Number.isFinite(m.value))) {",
        "    return { ok: false, error: 'value must be finite number or null' };",
        "  }",
        "  if (typeof m.unit !== 'string') return { ok: false, error: 'Missing unit' };",
        "  if (typeof m.timestamp_ms !== 'number' || !Number.isFinite(m.timestamp_ms) || m.timestamp_ms < 0) {",
        "    return { ok: false, error: 'timestamp_ms must be >= 0' };",
        "  }",
        "  if (typeof m.confidence !== 'number' || !Number.isFinite(m.confidence) || m.confidence < 0 || m.confidence > 1) {",
        "    return { ok: false, error: 'confidence must be in [0, 1]' };",
        "  }",
        "  if (!Array.isArray(m.quality_flags)) return { ok: false, error: 'quality_flags must be an array' };",
        "  for (const f of m.quality_flags) {",
        "    if (typeof f !== 'string' || !ALLOWED_QUALITY_FLAGS.has(f)) {",
        "      return { ok: false, error: `Unknown quality_flag: ${String(f)}` };",
        "    }",
        "  }",
        "  if (typeof m.source !== 'string' || !ALLOWED_METRIC_SOURCES.has(m.source)) {",
        "    return { ok: false, error: `Invalid metric source: ${String(m.source)}` };",
        "  }",
        "  return { ok: true };",
        "}",
        "",
    ]

    TS_OUT.write_text("\n".join(ts_lines), encoding="utf-8")
    print(f"Generated {CPP_OUT} ({len(regions)} regions) and {TS_OUT}")


if __name__ == "__main__":
    generate()
