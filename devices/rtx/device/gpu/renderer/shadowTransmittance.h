/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include "gpu/intersectRay.h"
#include "gpu/renderer/common.h" // RayType
#include "gpu/volumeIntegration.h"
#include "gpu/volumeIntervals.h"

// Interactive and Quality use RGB surface transmission. The separate V-only
// interval trace carries a query, never a surface attenuation payload.
// Fast and Debug keep their legacy opacity-over shadow programs.

namespace visrtx {

struct SurfaceShadow
{
  vec3 transmittance{1.f};
  const InstanceLightGPUData *target;
  uint32_t targetPrim;
};

VISRTX_DEVICE vec3 surfaceShadowTransmittance(ScreenSample &ss,
    const Ray &r,
    const InstanceLightGPUData *target = nullptr,
    uint32_t targetPrim = ~0u)
{
  SurfaceShadow shadow{vec3(1.f), target, targetPrim};
  intersectSurface(
      ss, r, RayType::SHADOW, &shadow, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
  return shadow.transmittance;
}

// Interactive AO is explicitly surface-only, even inside an opaque volume.
VISRTX_DEVICE float surfaceShadowOcclusion(ScreenSample &ss, const Ray &r)
{
  return 1.f - luminance(surfaceShadowTransmittance(ss, r));
}

VISRTX_DEVICE float interactiveVolumeShadowT(
    ScreenSample &ss, const Ray &r, bool preserveTransmittance = false)
{
  const float inverseRate = ss.frameData->renderer.params.interactive
                                .inverseVolumeSamplingRateShadows;
  float volume = 1.f;
  forEachOccurrenceInterval(ss, r, [&](const VolumeHit &hit) {
    VolumeMarch march{0.f, inverseRate};
    if (preserveTransmittance)
      march.transmittance = &volume;
    rayMarchVolume(ss, hit, march);
    if (!march.transmittance)
      volume *= 1.f - march.opacity;
    return volume > 0.f;
  });
  return volume;
}

VISRTX_DEVICE vec3 interactiveShadowTransmittance(
    ScreenSample &ss, const Ray &r)
{
  const vec3 surface = surfaceShadowTransmittance(ss, r);
  return surface == vec3(0.f) ? surface : surface * interactiveVolumeShadowT(ss, r);
}

VISRTX_DEVICE vec3 qualityVolumeShadowT(
    ScreenSample &ss, const Ray &r, bool preserveTransmittance = false)
{
  // The ratio tracker broadcasts scalar extinction to its vec3 accumulator.
  // Keep it separate from surface tint for contribution-weighted roulette.
  const bool previous = ss.preserveVolumeTransmittance;
  ss.preserveVolumeTransmittance = preserveTransmittance;
  vec3 volume(1.f);
  forEachOccurrenceInterval(ss, r, [&](const VolumeHit &hit) {
    ratioTrackTransmittanceVolume(ss, hit, volume);
    return volume.x > 0.f;
  });
  ss.preserveVolumeTransmittance = previous;
  return volume;
}

VISRTX_DEVICE vec3 qualityShadowTransmittance(ScreenSample &ss,
    const Ray &r,
    const InstanceLightGPUData *target = nullptr,
    uint32_t targetPrim = ~0u,
    bool preserveTransmittance = false)
{
  const vec3 surface = surfaceShadowTransmittance(ss, r, target, targetPrim);
  return surface == vec3(0.f)
      ? surface
      : surface * qualityVolumeShadowT(ss, r, preserveTransmittance);
}

} // namespace visrtx
