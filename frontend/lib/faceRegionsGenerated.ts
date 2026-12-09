// AUTO-GENERATED from shared/face_regions.json and shared/metric_schema.json
// Do not edit manually; run `python3 shared/generate_region_headers.py`.

export const FACE_REGIONS_VERSION = '1.0.0' as const;
export const METRIC_SCHEMA_VERSION = '1.0.0' as const;

export type FaceRegionId = 'forehead' | 'left_cheek' | 'right_cheek' | 'nose' | 'chin' | 'upper_lip' | 'lower_lip' | 'left_eyelid' | 'right_eyelid' | 'left_ear' | 'right_ear' | 'neck';
export type MetricQualityFlag = 'low_color_fidelity' | 'wb_drift' | 'ae_drift' | 'high_motion' | 'specular_glare' | 'occluded' | 'low_fps_nyquist' | 'no_baseline' | 'offline_fallback' | 'v4l2_unavailable' | 'background_oscillation' | 'low_pixel_count';
export type MetricSource = 'cpp20_engine' | 'offline_fallback';

export interface SharedFaceRegionSpec {
  readonly id: FaceRegionId;
  readonly label: string;
  readonly rppgEnabled: boolean;
  readonly colorEnabled: boolean;
  readonly landmarks: readonly number[];
  readonly bfm3dmmBoundsNorm: readonly [number, number, number, number];
  readonly offsetBelowChinRatio: number;
}

export interface MetricEnvelope {
  metric: string;
  value: number | null;
  delta_from_baseline?: number | null;
  unit: string;
  timestamp_ms: number;
  confidence: number;
  quality_flags: MetricQualityFlag[];
  source: MetricSource;
  region?: FaceRegionId | string | null;
  baseline_profile_id?: string | null;
}

export const ALLOWED_QUALITY_FLAGS: ReadonlySet<string> = new Set(['low_color_fidelity', 'wb_drift', 'ae_drift', 'high_motion', 'specular_glare', 'occluded', 'low_fps_nyquist', 'no_baseline', 'offline_fallback', 'v4l2_unavailable', 'background_oscillation', 'low_pixel_count']);
export const ALLOWED_METRIC_SOURCES: ReadonlySet<string> = new Set(['cpp20_engine', 'offline_fallback']);

export const SHARED_FACE_REGIONS: readonly SharedFaceRegionSpec[] = [
  {
    "id": "forehead",
    "label": "Forehead",
    "rppgEnabled": true,
    "colorEnabled": true,
    "landmarks": [
      10,
      151,
      9,
      108,
      107,
      69,
      104,
      68,
      67,
      109,
      338,
      297,
      337,
      336,
      299,
      333,
      298
    ],
    "bfm3dmmBoundsNorm": [
      -0.42,
      0.24,
      0.42,
      0.68
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "left_cheek",
    "label": "Left Cheek",
    "rppgEnabled": true,
    "colorEnabled": true,
    "landmarks": [
      280,
      330,
      347,
      346,
      352,
      411,
      425,
      426,
      427,
      376,
      366,
      348,
      349
    ],
    "bfm3dmmBoundsNorm": [
      -0.62,
      -0.26,
      -0.14,
      0.14
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "right_cheek",
    "label": "Right Cheek",
    "rppgEnabled": true,
    "colorEnabled": true,
    "landmarks": [
      50,
      101,
      118,
      117,
      123,
      187,
      205,
      206,
      207,
      147,
      137,
      119,
      120
    ],
    "bfm3dmmBoundsNorm": [
      0.14,
      -0.26,
      0.62,
      0.14
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "nose",
    "label": "Nose",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      168,
      6,
      197,
      195,
      5,
      4,
      1,
      2,
      98,
      327,
      48,
      278
    ],
    "bfm3dmmBoundsNorm": [
      -0.14,
      -0.14,
      0.14,
      0.24
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "chin",
    "label": "Chin",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      152,
      148,
      176,
      149,
      175,
      199,
      200,
      377,
      400,
      378,
      18
    ],
    "bfm3dmmBoundsNorm": [
      -0.24,
      -0.68,
      0.24,
      -0.38
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "upper_lip",
    "label": "Upper Lip",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      0,
      37,
      39,
      40,
      185,
      61,
      78,
      80,
      81,
      82,
      13,
      312,
      311,
      310,
      308,
      291,
      409,
      270,
      269,
      267
    ],
    "bfm3dmmBoundsNorm": [
      -0.26,
      -0.28,
      0.26,
      -0.15
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "lower_lip",
    "label": "Lower Lip",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      14,
      15,
      16,
      17,
      84,
      87,
      88,
      91,
      95,
      146,
      178,
      181,
      314,
      317,
      318,
      321,
      324,
      375,
      402,
      405
    ],
    "bfm3dmmBoundsNorm": [
      -0.26,
      -0.38,
      0.26,
      -0.26
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "left_eyelid",
    "label": "Left Eyelid",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      263,
      466,
      388,
      387,
      386,
      385,
      384,
      398,
      362,
      382,
      381,
      380,
      374,
      373,
      390,
      249
    ],
    "bfm3dmmBoundsNorm": [
      -0.46,
      0.08,
      -0.14,
      0.24
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "right_eyelid",
    "label": "Right Eyelid",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      33,
      246,
      161,
      160,
      159,
      158,
      157,
      173,
      133,
      155,
      154,
      153,
      145,
      144,
      163,
      7
    ],
    "bfm3dmmBoundsNorm": [
      0.14,
      0.08,
      0.46,
      0.24
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "left_ear",
    "label": "Left Ear",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      454,
      356,
      323,
      361,
      288,
      397
    ],
    "bfm3dmmBoundsNorm": [
      -0.84,
      -0.18,
      -0.58,
      0.2
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "right_ear",
    "label": "Right Ear",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      234,
      127,
      93,
      132,
      58,
      172
    ],
    "bfm3dmmBoundsNorm": [
      0.58,
      -0.18,
      0.84,
      0.2
    ],
    "offsetBelowChinRatio": 0.0
  },
  {
    "id": "neck",
    "label": "Neck",
    "rppgEnabled": false,
    "colorEnabled": true,
    "landmarks": [
      152,
      148,
      176,
      149,
      377,
      400,
      378
    ],
    "bfm3dmmBoundsNorm": [
      -0.3,
      -0.95,
      0.3,
      -0.66
    ],
    "offsetBelowChinRatio": 0.22
  }
] as const;

export const SHARED_FACE_REGIONS_MAP: Record<FaceRegionId, SharedFaceRegionSpec> = Object.fromEntries(
  SHARED_FACE_REGIONS.map((r) => [r.id, r])
) as Record<FaceRegionId, SharedFaceRegionSpec>;

export function validateMetricEnvelope(input: unknown): { ok: boolean; error?: string } {
  if (!input || typeof input !== 'object') return { ok: false, error: 'Envelope must be an object' };
  const m = input as Record<string, unknown>;
  if (typeof m.metric !== 'string' || m.metric.length === 0) return { ok: false, error: 'Missing metric name' };
  if (m.value !== null && (typeof m.value !== 'number' || !Number.isFinite(m.value))) {
    return { ok: false, error: 'value must be finite number or null' };
  }
  if (typeof m.unit !== 'string') return { ok: false, error: 'Missing unit' };
  if (typeof m.timestamp_ms !== 'number' || !Number.isFinite(m.timestamp_ms) || m.timestamp_ms < 0) {
    return { ok: false, error: 'timestamp_ms must be >= 0' };
  }
  if (typeof m.confidence !== 'number' || !Number.isFinite(m.confidence) || m.confidence < 0 || m.confidence > 1) {
    return { ok: false, error: 'confidence must be in [0, 1]' };
  }
  if (!Array.isArray(m.quality_flags)) return { ok: false, error: 'quality_flags must be an array' };
  for (const f of m.quality_flags) {
    if (typeof f !== 'string' || !ALLOWED_QUALITY_FLAGS.has(f)) {
      return { ok: false, error: `Unknown quality_flag: ${String(f)}` };
    }
  }
  if (typeof m.source !== 'string' || !ALLOWED_METRIC_SOURCES.has(m.source)) {
    return { ok: false, error: `Invalid metric source: ${String(m.source)}` };
  }
  return { ok: true };
}
