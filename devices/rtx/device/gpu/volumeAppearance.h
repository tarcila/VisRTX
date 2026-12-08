// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu/volumeIntegration.h"

namespace visrtx {

struct AppearanceIntegral
{
  vec3 color{0.f}; // transfer-function appearance, excluding the endpoint
  vec3 physicalAlbedo{0.f};
  vec3 radiance{0.f};
  float opacity{};
  float physicalOpacity{};
  float transmission{1.f};
  float depth{std::numeric_limits<float>::max()};
  uint32_t objID{~0u}, instID{~0u};
  vec3 normal{0.f};
};

namespace detail {

VISRTX_DEVICE float appearanceSpacing(const VolumeHit &hit, float inverseRate)
{
  return hit.volume->stepSize * inverseRate / glm::length(hit.localRay.dir);
}

VISRTX_DEVICE vec4 evaluateAppearance(ScreenSample &ss,
    const VolumeHit &hit,
    float t,
    vec3 *normal,
    vec3 *emission,
    float *bias)
{
  if (hit.volume->type == VolumeType::MDL)
    return optixDirectCall<vec4>(
        volumeCallableIndex(ss, hit, VolumeShaderEntryPoints::AppearanceSample),
        &ss, &hit, t, normal, emission, bias);
  if (bias && hit.volume->type == VolumeType::PRINCIPLED)
    *bias = hit.volume->data.principled.anisotropy;
  const auto &field = getSpatialFieldData(*ss.frameData, hit.volume->field);
  return optixDirectCall<vec4>(uint32_t(field.samplerCallableIndex)
          + uint32_t(SpatialFieldSamplerEntryPoints::AppearanceSample),
      &field, &hit, t, normal);
}

// One weighted lighting candidate for the mixed portions of a camera/reflected
// segment. The candidate includes the shared prefix transmission, not the
// transmission of the medium it was sampled from in isolation.
struct MixedScatterGuide
{
  double mass{};
  VolumeScatterSample sample{};

  VISRTX_DEVICE void observe(PCGState &rng, float t, float g, vec3 weight)
  {
    const double w = glm::max(weight.x, glm::max(weight.y, weight.z));
    if (!(w > 0.))
      return;
    mass += w;
    if (pcg_uniform(&rng) * mass < w)
      sample = {t, g, weight / float(w)};
  }
};

VISRTX_DEVICE void marchMixedSegment(ScreenSample &ss,
    const ActiveVolumes &active,
    float rayStart,
    float inverseRate,
    float phase,
    bool needNormal,
    bool hdrVolume,
    bool skipRegistered,
    bool emissionOnly,
    AppearanceIntegral &out,
    MixedScatterGuide *guide)
{
  float h = std::numeric_limits<float>::infinity();
  active.forEach([&](const VolumeInterval &v) {
    const float step = appearanceSpacing(v.hit, inverseRate);
    if (step > 0.f)
      h = fminf(h, step);
  });
  if (!isfinite(h))
    return;

  const double length = double(active.hi) - active.lo;
  const double first = h - fmod(double(active.lo) - rayStart, double(h));
  const double entryT = out.transmission;
  double tau = 0.;
  double start = 0.;
  for (double cell = 0.; start < length; ++cell) {
    const double end = fmin(length, first + cell * h);
    const float ds = float(end - start);
    const float t = fminf(float(active.lo + (start + phase * (end - start))),
        nextafterf(active.hi, active.lo));
    double sum = 0., physicalSigma = 0., opaqueSigma = 0.;
    glm::dvec3 opaqueColor(0.);
    float strongest = 0.f;
    glm::dvec3 weightedColor(0.), weightedAlbedo(0.), source(0.);
    const bool seekingDepth = out.depth == std::numeric_limits<float>::max();
    VolumeHit winner;
    // Pick a medium proportional to its scattering weight at this position.
    // Combine this reservoir with the one over positions after obtaining T dx.
    MixedScatterGuide atPoint;
    active.forEach([&](const VolumeInterval &v) {
      const float step = appearanceSpacing(v.hit, inverseRate);
      if (!(step > 0.f && isfinite(step)))
        return;
      const auto &hit = v.hit;
      const bool physical = volumeEvent(*hit.volume) == VolumeEvent::Scatter;
      vec3 j(0.f);
      float bias = 0.f;
      const bool deposit = hit.volume->type == VolumeType::MDL
          && !(skipRegistered && registeredVolumeEmitter(ss.frameData->world, hit));
      const vec4 sample = evaluateAppearance(ss, hit, t, nullptr,
          deposit ? &j : nullptr, guide && physical ? &bias : nullptr);
      source += glm::dvec3(j);
      const float sigma = fabsf(sample.w);
      if (!(sigma > 0.f))
        return;
      const auto weighted = double(sigma) * glm::dvec3(vec3(sample));
      sum += sigma;
      const bool exactOpaque = hdrVolume && !physical && sample.w < 0.f;
      if (exactOpaque) {
        opaqueSigma += sigma;
        opaqueColor += weighted;
      }
      if (physical) {
        physicalSigma += sigma;
        weightedAlbedo += weighted;
        if (guide)
          atPoint.observe(ss.rs, t, bias, vec3(weighted));
      } else if (!emissionOnly)
        weightedColor += weighted;
      const float priority = exactOpaque ? INFINITY : sigma;
      if (seekingDepth && priority > strongest) {
        strongest = priority;
        winner = hit;
      }
    });

    const double T = entryT * exp(-tau);
    if (opaqueSigma > 0.) {
      if (!emissionOnly)
        out.color += vec3((T / opaqueSigma) * opaqueColor);
      out.opacity = 1.f;
      out.transmission = 0.f;
    } else {
      const double opticalDepth = sum * ds;
      const double alpha = -expm1(-opticalDepth);
      const double integral = T * (sum > 0. ? alpha / sum : ds);
      out.color += vec3(integral * weightedColor);
      out.physicalAlbedo += vec3(integral * weightedAlbedo);
      out.radiance += vec3(integral * source);
      out.physicalOpacity += float(integral * physicalSigma);
      if (guide && atPoint.mass > 0.)
        guide->observe(ss.rs, t, atPoint.sample.anisotropy,
            vec3((atPoint.mass * integral) * glm::dvec3(atPoint.sample.weight)));
      tau += opticalDepth;
      out.transmission = float(entryT * exp(-tau));
      out.opacity += float(T * alpha);
    }
    if (seekingDepth && strongest > 0.f && out.opacity > .01f) {
      out.depth = t;
      out.objID = winner.volume->id;
      out.instID = winner.instance->id;
      if (needNormal)
        evaluateAppearance(ss, winner, t, &out.normal, nullptr, nullptr);
    }
    if (hdrVolume ? out.transmission == 0.f : out.opacity >= .999f) {
      if (!hdrVolume) {
        out.opacity = 1.f;
        out.transmission = 0.f;
      }
      break;
    }
    start = end;
  }
}

} // namespace detail

template <typename Scatter = std::nullptr_t>
VISRTX_DEVICE AppearanceIntegral marchAppearance(ScreenSample &ss,
    Ray clipped,
    float inverseSamplingRate,
    bool needNormal,
    Scatter shadeScatter = nullptr,
    bool hdrVolume = false,
    bool skipRegistered = false,
    bool emissionOnly = false)
{
  AppearanceIntegral out;
  float phase = -1.f;
  detail::MixedScatterGuide guide;
  bool lighting = false;
  if constexpr (!std::is_same_v<Scatter, std::nullptr_t>)
    lighting = shadeScatter.enabled();
  auto visit = [&](bool mixed, float, float, const ActiveVolumes &active) {
    if (mixed) {
      if (phase < 0.f)
        phase = pcg_uniform(&ss.rs);
      detail::marchMixedSegment(ss, active, clipped.t.lower, inverseSamplingRate,
          phase, needNormal, hdrVolume, skipRegistered, emissionOnly, out,
          lighting ? &guide : nullptr);
    } else {
      // Isolated media retain their macrocell skips, first-hit threshold and
      // the physical medium's isolated scattering position guide.
      active.forEach([&](const VolumeInterval &v) {
        const auto &hit = v.hit;
        const float step = detail::appearanceSpacing(hit, inverseSamplingRate);
        if (!(step > 0.f && isfinite(step)))
          return;
        const bool physical = volumeEvent(*hit.volume) == VolumeEvent::Scatter;
        const bool deposit = hit.volume->type == VolumeType::MDL
            && !(skipRegistered && registeredVolumeEmitter(ss.frameData->world, hit));
        vec3 normal(0.f);
        VolumeMarch march{out.opacity, inverseSamplingRate};
        march.albedo = emissionOnly ? nullptr
            : physical ? &out.physicalAlbedo : &out.color;
        march.normal = needNormal ? &normal : nullptr;
        march.emission = deposit ? &out.radiance : nullptr;
        march.transmittance = hdrVolume ? &out.transmission : nullptr;
        VolumeScatterSample sample;
        if (physical && lighting)
          march.scatter = &sample;
        const float t = rayMarchVolume(ss, hit, march);
        if (physical)
          out.physicalOpacity += march.opacity - out.opacity;
        out.opacity = march.opacity;
        if (!hdrVolume)
          out.transmission = 1.f - out.opacity;
        if constexpr (!std::is_same_v<Scatter, std::nullptr_t>) {
          if (march.scatter && glm::any(glm::greaterThan(sample.weight, vec3(0.f))))
            out.radiance += shadeScatter(ss, clipped, sample);
        }
        if (t < out.depth) {
          out.depth = t;
          out.objID = hit.volume->id;
          out.instID = hit.instance->id;
          out.normal = normal;
        }
      });
    }
    return hdrVolume ? out.transmission > 0.f : out.opacity < .99f;
  };
  forEachActiveSegment(ss, clipped, visit);
  if constexpr (!std::is_same_v<Scatter, std::nullptr_t>) {
    if (guide.mass > 0.) {
      guide.sample.weight = vec3(guide.mass * glm::dvec3(guide.sample.weight));
      out.radiance += shadeScatter(ss, clipped, guide.sample);
    }
  }
  return out;
}

} // namespace visrtx
