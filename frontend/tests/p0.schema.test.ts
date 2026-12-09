import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  SHARED_FACE_REGIONS,
  SHARED_FACE_REGIONS_MAP,
  validateMetricEnvelope,
} from '../lib/faceRegionsGenerated.ts';

test('P0-5: Generated TS face regions stay 1:1 with shared/face_regions.json (all 12 regions)', () => {
  const jsonPath = path.resolve(process.cwd(), '..', 'shared', 'face_regions.json');
  const raw = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
  assert.equal(SHARED_FACE_REGIONS.length, 12);
  assert.equal(SHARED_FACE_REGIONS.length, raw.regions.length);

  for (const r of raw.regions) {
    const gen = SHARED_FACE_REGIONS_MAP[r.id as keyof typeof SHARED_FACE_REGIONS_MAP];
    assert.ok(gen, `Missing region ${r.id}`);
    assert.deepEqual([...gen.landmarks], r.landmarks);
    for (const idx of gen.landmarks) {
      assert.ok(idx >= 0 && idx < 468, `Landmark out of 468 bounds: ${idx}`);
    }
  }
});

test('P0-1 / Schema: validateMetricEnvelope accepts valid C++ and offline_fallback envelopes', () => {
  const validCpp = {
    metric: 'rppg.bpm',
    value: 71.8,
    delta_from_baseline: 1.2,
    unit: 'bpm',
    timestamp_ms: 15420.5,
    confidence: 0.89,
    quality_flags: [],
    source: 'cpp20_engine',
    region: 'forehead',
    baseline_profile_id: '550e8400-e29b-41d4-a716-446655440000',
  };
  assert.equal(validateMetricEnvelope(validCpp).ok, true);

  const validFallback = {
    metric: 'pain.pspi',
    value: 0.4,
    unit: 'pspi_0_10',
    timestamp_ms: 15420.5,
    confidence: 0.5,
    quality_flags: ['offline_fallback', 'no_baseline'],
    source: 'offline_fallback',
  };
  assert.equal(validateMetricEnvelope(validFallback).ok, true);
});

test('P0-1 / Schema: validateMetricEnvelope rejects invalid confidence, timestamps, flags, and sources', () => {
  const base = {
    metric: 'color.forehead.a_star',
    value: 12.1,
    unit: 'cielab_a',
    timestamp_ms: 100,
    confidence: 0.8,
    quality_flags: [],
    source: 'cpp20_engine',
  };

  assert.equal(validateMetricEnvelope({ ...base, confidence: 1.25 }).ok, false);
  assert.equal(validateMetricEnvelope({ ...base, confidence: -0.1 }).ok, false);
  assert.equal(validateMetricEnvelope({ ...base, timestamp_ms: -5 }).ok, false);
  assert.equal(validateMetricEnvelope({ ...base, quality_flags: ['bad_flag'] }).ok, false);
  assert.equal(validateMetricEnvelope({ ...base, source: 'cloud_api' }).ok, false);
  assert.equal(validateMetricEnvelope({ ...base, metric: '' }).ok, false);
});

test('P0-2: Color integrity guard — faceTextureModule never imported by measurement libs', () => {
  const measurementFiles = [
    '../lib/facialMath.ts',
    '../lib/biomarkerAnalyzer.ts',
    '../lib/p0TelemetryClient.ts',
    '../lib/microSignalFusion.ts',
  ];
  for (const rel of measurementFiles) {
    const abs = path.resolve(process.cwd(), 'tests', rel);
    const src = fs.readFileSync(abs, 'utf8');
    assert.equal(
      src.includes('cleanFaceTextureBaker') || src.includes('faceTextureModule'),
      false,
      `${rel} must never read rendered textures for measurements`
    );
  }
});
