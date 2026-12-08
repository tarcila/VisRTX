// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu/intersectRay.h"
#include "gpu/renderer/common.h"

namespace visrtx {

enum class QualityEventKind
{
  Miss,
  Surface,
  Proxy,
  Volume
};

struct QualityVolumeEvent
{
  vec3 albedo;
  float extinction;
  vec3 normal;
  float depth;
  uint32_t objID, instID;
  VolumeOccurrenceKey occurrence;
  VolumeEvent event;
  float anisotropy;
  float depthCorrection;
};

struct QualityEvent
{
  QualityEventKind kind{QualityEventKind::Miss};
  SurfaceHit surface;
  QualityVolumeEvent volume;
};

struct QualityQuery
{
  uint64_t segmentKey;
  QualityEvent result;
};

// A new segment starts after every scatter OR coverage pass-through. Its
// ordinal is local to the sample, not to a callback or an SBT record.
VISRTX_DEVICE uint64_t qualitySegmentKey(uint32_t sample, uint32_t segment)
{
  return (uint64_t(sample) << 32) | segment;
}

VISRTX_DEVICE ScreenSample qualityOccurrenceSample(
    const ScreenSample &ss, uint64_t segmentKey, VolumeOccurrenceKey occurrence)
{
  ScreenSample local = ss;
  const uint64_t pixel = (uint64_t(ss.pixel.y) << 32) | ss.pixel.x;
  const uint64_t binding =
      (uint64_t(occurrence.placement) << 32) | occurrence.binding;
  // Mix the occurrence into BOTH the initial state and the PCG increment:
  // most homogeneous walks consume only the first free-flight variate.
  const uint64_t stream = detail::pcg_mix64(binding);
  const uint64_t seed =
      detail::pcg_mix64(detail::pcg_mix64(pixel) ^ segmentKey);
  pcg_init(&local.rs, detail::pcg_mix64(seed ^ stream), stream);
  return local;
}

VISRTX_DEVICE QualityEvent traceQualityEvent(
    ScreenSample &ss, Ray ray, uint32_t mask, uint64_t segmentKey)
{
  QualityQuery query{segmentKey, {}};
  if (ray.t.lower < ray.t.upper && ss.frameData->world.worldTraversable) {
    // The legacy surface/volume payload bit is unused by this row: each class
    // has its own hit group. A candidate may only publish in closest-hit.
    detail::launchRay(ss,
        ray,
        RayType::PRIMARY,
        false,
        &query,
        primaryRayOptiXFlags(ss.frameData->renderer),
        mask);
  }
  return query.result;
}

} // namespace visrtx
