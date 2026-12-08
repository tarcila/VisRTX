/*
 * Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cstdint>

namespace visrtx {

// Each renderer supplies one row per ray type. GAS index selects a binding
// within the typed instance record, not another SBT slot (trace stride zero).
enum : uint32_t
{
  SBT_TRIANGLE_OFFSET,
  SBT_CURVE_OFFSET,
  SBT_CUSTOM_OFFSET,
  SBT_VOLUME_OFFSET,
  SBT_LIGHT_PROXY_OFFSET,
  NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES
};

// Renderer-specific primary/shadow rows are followed by a common query row.
// Only its volume slot is reachable (VISRTX_MASK_VOLUME).
constexpr uint32_t SBT_VOLUME_INTERVAL_RAY = 2;

// Shared by the host record builder and the device trace. The instance's
// primitive-class offset selects a record relative to this row base.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t hitgroupSbtRowOffset(uint32_t rayType)
{
  return rayType * NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES;
}

// Must match the order in which the shaders are pushed to the SBT in
// Renderer.cpp
enum class SurfaceShaderEntryPoints
{
  Initialize = 0,
  EvaluateNextRay,
  EvaluateTint,
  EvaluateOpacity,
  EvaluateEmission,
  EvaluateTransmission,
  EvaluateNormal,
  EvalBsdf,
  EvaluatePdf,
  Count
};

// Three segment operations and an MDL-only point-source evaluator.
enum class VolumeShaderEntryPoints
{
  SampleDistance,
  RatioTrackTransmittance,
  RayMarchVolume,
  PointEmission,
  AppearanceSample,
  Count
};

enum class SpatialFieldSamplerEntryPoints
{
  // Heavy Woodcock-loop bodies live as per-variant direct-callables in each
  // sampler PTX module. Present for every field family. Renderer wrappers in
  // volumeIntegration.h compute (samplerCallableIndex + offset) and invoke via
  // optixDirectCall.
  SampleDistance = 0,
  RatioTrackTransmittance,
  RayMarchVolume,
  AppearanceSample, // field/TF at one shared lattice position
  Count, // built-in families reserve this many callable slots

  // Custom-field-only hooks. Built-in families sample inline — their concrete
  // state type resolves sampleValue/sampleNormal by ADL inside the Woodcock
  // body — so they never dispatch these through the SBT. Custom fields route
  // back through the SBT (callable-in-callable) because the user sampler is
  // compiled into these callables.
  Init = Count,
  SampleValue,
  SampleNormal,
  CustomCount // custom field reserves this many callable slots
};

enum class SbtCallableEntryPoints : uint32_t
{
  Invalid = ~0u,
  Matte = 0,
  PBR = Matte + int(SurfaceShaderEntryPoints::Count),
  SpatialFieldSamplerRegular = PBR + int(SurfaceShaderEntryPoints::Count),
  SpatialFieldSamplerNvdbFp4 =
      SpatialFieldSamplerRegular + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbFp8 =
      SpatialFieldSamplerNvdbFp4 + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbFp16 =
      SpatialFieldSamplerNvdbFp8 + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbFpN =
      SpatialFieldSamplerNvdbFp16 + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbFloat =
      SpatialFieldSamplerNvdbFpN + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerRectilinear =
      SpatialFieldSamplerNvdbFloat + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbRectilinearFp4 = SpatialFieldSamplerRectilinear
      + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbRectilinearFp8 = SpatialFieldSamplerNvdbRectilinearFp4
      + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbRectilinearFp16 = SpatialFieldSamplerNvdbRectilinearFp8
      + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbRectilinearFpN = SpatialFieldSamplerNvdbRectilinearFp16
      + int(SpatialFieldSamplerEntryPoints::Count),
  SpatialFieldSamplerNvdbRectilinearFloat =
      SpatialFieldSamplerNvdbRectilinearFpN
      + int(SpatialFieldSamplerEntryPoints::Count),
  // Generic custom field sampler - dispatches to specific types at runtime
  // based on CustomFieldType in the field data
  SpatialFieldSamplerCustom = SpatialFieldSamplerNvdbRectilinearFloat
      + int(SpatialFieldSamplerEntryPoints::Count),
  Last = SpatialFieldSamplerCustom
      + int(SpatialFieldSamplerEntryPoints::CustomCount),
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t mdlSurfaceCallableIndex(
    uint32_t implementation, SurfaceShaderEntryPoints entry)
{
  return implementation == ~0u ? ~0u
                               : uint32_t(SbtCallableEntryPoints::Last)
          + implementation * uint32_t(SurfaceShaderEntryPoints::Count)
          + uint32_t(entry);
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t mdlVolumeCallableBase(
    uint32_t implementationSlots)
{
  return uint32_t(SbtCallableEntryPoints::Last)
      + implementationSlots * uint32_t(SurfaceShaderEntryPoints::Count);
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t mdlVolumeCallableIndex(
    uint32_t base, uint32_t implementation, VolumeShaderEntryPoints entry)
{
  return base == ~0u || implementation == ~0u
      ? ~0u
      : base + implementation * uint32_t(VolumeShaderEntryPoints::Count)
          + uint32_t(entry);
}

} // namespace visrtx
