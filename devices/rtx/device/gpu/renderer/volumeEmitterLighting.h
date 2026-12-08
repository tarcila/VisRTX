// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu/evalShading.h"
#include "gpu/renderer/common.h"
#include "gpu/qualityEvent.h"
#include "gpu/volumeIntegration.h"
#include "gpu/volumeLightMeasure.h"

namespace visrtx {
enum class VolumeLightReceiver
{
  None,
  EvalOnly,
  MatchedContinuation
};

VISRTX_DEVICE VolumeLightReceiver volumeLightReceiver(
    const MaterialShadingState &s, const MaterialGPUData &material)
{
  if (s.callableBaseIndex == uint32_t(SbtCallableEntryPoints::Matte))
    return VolumeLightReceiver::EvalOnly;
  if (s.callableBaseIndex != uint32_t(SbtCallableEntryPoints::PBR))
    return material.matchedMdlDiffuse ? VolumeLightReceiver::MatchedContinuation
                                      : VolumeLightReceiver::None;
  const auto &p = s.data.physicallyBased;
  const bool diffuse = p.metallic == 0 && p.specular == 0 && p.transmission == 0
      && p.clearcoat == 0 && p.iridescence == 0 && p.sheenColor == vec3(0.f);
  return diffuse ? VolumeLightReceiver::MatchedContinuation
                 : VolumeLightReceiver::None;
}

VISRTX_DEVICE double uncoveredVolumeRayFraction(
    ScreenSample &ss, const SurfaceHit &hit)
{
  if (hit.isLightProxy() || hit.material->isFullyOpaque)
    return 0.;
  MaterialShadingState state;
  materialInitShading(&state, *ss.frameData, *hit.material, hit);
  return 1. - materialEvaluateOpacity(state);
}

// Expected straight-through coverage, not BSDF transmission. A proxy is a
// terminal hit for a quality continuation as well. Walk closest hits in
// order so the remaining transparency-depth budget has its usual meaning.
template <bool QualityTrace>
VISRTX_DEVICE double volumeConnectionCoverage(
    ScreenSample &ss, Ray ray, int layers)
{
  double v = 1.;
  while (ray.t.lower < ray.t.upper) {
    SurfaceHit hit{};
    if constexpr (QualityTrace) {
      // Quality's primary SBT row expects a QualityQuery, even with only
      // surfaces and proxies enabled. No volume candidate uses the key here.
      hit = traceQualityEvent(ss, ray, secondaryWithAllLightsMask(), 0).surface;
    } else {
      intersectSurface(ss,
          ray,
          RayType::PRIMARY,
          &hit,
          primaryRayOptiXFlags(ss.frameData->renderer),
          secondaryWithAllLightsMask());
    }
    if (!hit.foundHit)
      break;
    if (layers-- <= 0)
      return 0.;
    v *= uncoveredVolumeRayFraction(ss, hit);
    if (!(v > 0.f))
      return 0.f;
    ray.t.lower = nextafterf(hit.t, INFINITY);
  }
  return v;
}

// receiverFactor is f*cos or albedo*phase (in preview the caller supplies
// L*T*sigma_s instead of a collision albedo). mediumVisibility is the
// renderer's tracking/marching policy. Neither callback runs in a callable.
template <bool QualityTrace = false, class Receiver, class Medium>
__device__ VISRTX_FORCE_INLINE vec3 sampleVolumeLighting(ScreenSample &ss,
    const vec3 &x,
    const vec3 &surfaceOrigin,
    bool excludeContaining,
    int layers,
    Receiver receiverFactor,
    Medium mediumVisibility)
{
  const auto &fd = *ss.frameData;
  const auto &w = fd.world;
  if (!w.numVolumeEmitters)
    return vec3(0.f);
  const auto &e =
      w.volumeEmitters[pcg_uniform_index(&ss.rs, w.numVolumeEmitters)];
  VolumeHit hit{};
  hit.instance = &w.volumeInstances[e.instance];
  hit.domainIndex = e.domain;
  hit.volume = &fd.registry.volumes[hit.instance->bindings[e.domain].volume];
  if (excludeContaining && !outsideVolumeEmitter(hit, x))
    return vec3(0.f);
  const auto &box = hit.volume->bounds;
  vec3 p;
  for (int c = 0; c < 3; ++c)
    p[c] = glm::mix(box.lower[c], box.upper[c], pcg_uniform(&ss.rs));
  const vec3 y = xfmPoint(hit.instance->objectToWorld, p);
  const auto connection = volumeConnectionGeometry(x, y);
  if (connection.squared == 0.)
    return vec3(0.f);
  const auto factor = receiverFactor(connection.direction);
  if (!glm::any(glm::greaterThan(factor, vec3(0.f))))
    return vec3(0.f);
  const vec3 j = optixDirectCall<vec3>(
      volumeCallableIndex(ss, hit, VolumeShaderEntryPoints::PointEmission),
      &ss,
      &hit,
      &p);
  if (!glm::any(glm::greaterThan(j, vec3(0.f))))
    return vec3(0.f);
  double visibility = 1.;
  if (w.worldTraversable) {
    const auto surface = surfaceOrigin == x
        ? connection
        : volumeConnectionGeometry(surfaceOrigin, y);
    if (surface.distance > 0.)
      visibility = volumeConnectionCoverage<QualityTrace>(ss,
          {surfaceOrigin, surface.direction, {0.f, float(surface.distance)}},
          layers);
    if (visibility == 0.)
      return vec3(0.f);
  }
  // The surface self-hit offset does NOT shorten the integration through the
  // receiver or emitter. Medium ray parameter remains in world distances.
  const float T = mediumVisibility(
      Ray{x, connection.direction, {0.f, float(connection.distance)}});
  if (!(T > 0.f))
    return vec3(0.f);
  const double weight =
      volumeConnectionScale(
          w.numVolumeEmitters, e.worldVolume, connection.squared)
      * visibility * T;
  return vec3(glm::min(
      glm::dvec3(FLT_MAX), glm::dvec3(j) * glm::dvec3(factor) * weight));
}
} // namespace visrtx
