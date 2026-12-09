// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu/appearanceLattice.h"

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

// One weighted lighting candidate for the mixed portions of a camera/reflected
// segment. The candidate includes the shared prefix transmission, not the
// transmission of the medium it was sampled from in isolation.
struct MixedScatterGuide
{
  double mass{};
  VolumeScatterSample sample{};

  VISRTX_DEVICE bool select(PCGState &rng, double w)
  {
    if (!(w > 0.))
      return false;
    const bool first = mass == 0.;
    mass += w;
    return first || pcg_uniform(&rng) * mass < w;
  }

  VISRTX_DEVICE void observe(PCGState &rng, float t, float g, glm::dvec3 weight)
  {
    const double w = glm::max(weight.x, glm::max(weight.y, weight.z));
    if (select(rng, w))
      sample = {t, g, vec3(weight / w)};
  }
};

// Ask the isolated callable for its actual position, bias and T*sigma_s/pdf.
// Its scratch march must not deposit opacity, emission, albedo or AOVs again.
VISRTX_DEVICE void guideSoleScatterer(const AppearanceComponent &component,
    const VolumeInterval &member,
    const AppearanceIntegral &entry,
    bool hdrVolume,
    MixedScatterGuide &guide)
{
  auto &ss = component.src.ss;
  VolumeScatterSample sample;
  float T = entry.transmission;
  VolumeMarch march{entry.opacity, component.inverseRate};
  march.transmittance = hdrVolume ? &T : nullptr;
  march.scatter = &sample;
  // The callable validates MDL emission while classifying camera samples.
  // Preserve that contract, but discard the isolated emission integral.
  vec3 unusedEmission(0.f);
  if (depositAppearanceEmission(
          ss.frameData->world, member.hit, component.skipRegistered))
    march.emission = &unusedEmission;
  rayMarchVolume(ss, member.hit, march);
  if (glm::any(glm::greaterThan(sample.weight, vec3(0.f)))) {
    const auto p = component.prefix(sample.t, member.key, hdrVolume);
    guide.observe(ss.rs,
        sample.t,
        sample.anisotropy,
        exp(-p.otherTau) * glm::dvec3(sample.weight));
  }
}

template <int Capacity>
VISRTX_DEVICE void marchMixedComponent(const AppearanceComponent &component,
    bool needNormal,
    bool hdrVolume,
    bool emissionOnly,
    AppearanceIntegral &out,
    MixedScatterGuide *guide)
{
  auto &ss = component.src.ss;
  AppearanceSweep<Capacity> sweep(component);
  const double entryT = out.transmission, entryOpacity = out.opacity;
  double tau = 0., physicalOpacity = 0.;
  glm::dvec3 color(0.), albedo(0.), radiance(0.);
  for (double start = 0.; start < double(component.hi) - component.lo;) {
    double sum = 0., physicalSigma = 0., opaqueSigma = 0.;
    glm::dvec3 opaqueColor(0.), weightedColor(0.), weightedAlbedo(0.),
        source(0.);
    const bool seekingDepth = out.depth == std::numeric_limits<float>::max();
    float strongest = 0.f, winnerT = 0.f;
    VolumeHit winner;
    MixedScatterGuide atPoint;
    const double end =
        sweep.at(start, guide != nullptr, [&](const AppearanceLattice &v) {
          const auto &hit = v.run.hit;
          const auto &cell = v.cell;
          source += glm::dvec3(cell.source);
          const float sigma = fabsf(cell.sample.w);
          if (!(sigma > 0.f))
            return;
          const auto weighted = double(sigma) * glm::dvec3(vec3(cell.sample));
          sum += sigma;
          const bool physical =
              volumeEvent(*hit.volume) == VolumeEvent::Scatter;
          const bool exactOpaque =
              hdrVolume && !physical && cell.sample.w < 0.f;
          if (exactOpaque) {
            opaqueSigma += sigma;
            opaqueColor += weighted;
          }
          if (physical) {
            physicalSigma += sigma;
            weightedAlbedo += weighted;
            if (guide)
              atPoint.observe(ss.rs, cell.sampleT, cell.bias, weighted);
          } else if (!emissionOnly)
            weightedColor += weighted;
          const float priority = exactOpaque ? INFINITY : sigma;
          if (seekingDepth && priority > strongest) {
            strongest = priority;
            winner = hit;
            winnerT = cell.sampleT;
          }
        });

    const double ds = end - start;
    const double T = entryT * exp(-tau);
    const double priorTau = tau;
    if (opaqueSigma > 0.) {
      if (!emissionOnly)
        color += (T / opaqueSigma) * opaqueColor;
      out.opacity = 1.f;
      out.transmission = 0.f;
    } else {
      const double opticalDepth = sum * ds;
      const double alpha = -expm1(-opticalDepth);
      const double integral = T * (sum > 0. ? alpha / sum : ds);
      color += integral * weightedColor;
      albedo += integral * weightedAlbedo;
      radiance += integral * source;
      physicalOpacity += integral * physicalSigma;
      // The member reservoir is conditional on this span. Its total
      // scattering mass times the camera integral is the span's weight.
      // Within the selected span the density is proportional to exp(-sum*x),
      // not uniform and not tied to the phase used to look up coefficients.
      if (guide && guide->select(ss.rs, atPoint.mass * integral)) {
        const double x = -log1p(-pcg_uniform(&ss.rs) * alpha) / sum;
        guide->sample = atPoint.sample;
        guide->sample.t = fminf(float(component.lo + (start + x)),
            nextafterf(float(component.lo + end), float(component.lo + start)));
      }
      tau += opticalDepth;
      out.transmission = float(entryT * exp(-tau));
      out.opacity = float(entryOpacity - entryT * expm1(-tau));
    }
    if (seekingDepth && strongest > 0.f && out.opacity > .01f) {
      const double crossingTau = -log1p(-(.01 - entryOpacity) / entryT);
      const double delta =
          opaqueSigma > 0. ? 0. : (crossingTau - priorTau) / sum;
      out.depth = float(component.lo + (start + fmin(ds, fmax(0., delta))));
      out.objID = winner.volume->id;
      out.instID = winner.instance->id;
      if (needNormal)
        evaluateAppearance(ss, winner, winnerT, &out.normal, nullptr, nullptr);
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
  out.color += vec3(color);
  out.physicalAlbedo += vec3(albedo);
  out.radiance += vec3(radiance);
  out.physicalOpacity += float(physicalOpacity);
}

} // namespace detail

template <typename Scatter = std::nullptr_t, int Capacity = 8>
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
  VolumeInterval intervals[Capacity];
  detail::IntervalSource src{ss, clipped, nullptr, 0};
  if (!detail::collectIntervals(src, intervals))
    return out;
  auto isolated = [&](const VolumeHit &hit, bool mixedBounds) {
    const float step = detail::appearanceSpacing(hit, inverseSamplingRate);
    if (!(step > 0.f && isfinite(step)))
      return;
    const bool physical = volumeEvent(*hit.volume) == VolumeEvent::Scatter;
    const bool deposit = detail::depositAppearanceEmission(
        ss.frameData->world, hit, skipRegistered);
    vec3 normal(0.f);
    VolumeMarch march{out.opacity, inverseSamplingRate};
    march.albedo = emissionOnly ? nullptr
        : physical              ? &out.physicalAlbedo
                                : &out.color;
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
      // A finite sample beside a sparse hole can have an undefined
      // gradient. Keep the overlap path's finite normal AOV in that case.
      out.normal = mixedBounds && !isfinite(glm::dot(normal, normal))
          ? vec3(0.f)
          : normal;
    }
  };
  auto keepGoing = [&] {
    return hdrVolume ? out.transmission > 0.f : out.opacity < .99f;
  };
  detail::forEachVolumeComponent(
      src, [&](float lo, float hi, const VolumeHit *single) {
        if (single) {
          isolated(*single, false);
          return keepGoing();
        }
        for (float cursor = lo; cursor < hi && keepGoing();) {
          // Reserve, don't consume, the mixed phase. If only one sampled
          // contributor survives, the isolated call must see the original RNG.
          auto stream = ss.rs;
          const float isolatedPhase = pcg_uniform(&stream);
          const float reserved = phase < 0.f ? isolatedPhase : phase;
          detail::AppearanceComponent component{
              src, lo, hi, inverseSamplingRate, reserved, skipRegistered};
          const auto group = component.nextGroup(cursor, isolatedPhase);
          if (!group.first.hit.foundHit)
            break;
          if (!group.mixed)
            isolated(group.first.hit, true);
          else {
            component.lo = group.first.lo;
            component.hi = group.hi;
            VolumeInterval member;
            const int scattering = lighting ? component.scatterers(member) : 0;
            // The first isolated draw already supplies the reserved phase.
            // Never spend an extra draw on probing a neighbor.
            if (phase < 0.f) {
              phase = reserved;
              if (scattering != 1)
                ss.rs = stream;
            }
            if (scattering == 1)
              detail::guideSoleScatterer(
                  component, member, out, hdrVolume, guide);
            detail::marchMixedComponent<Capacity>(component,
                needNormal,
                hdrVolume,
                emissionOnly,
                out,
                scattering > 1 ? &guide : nullptr);
          }
          cursor = group.hi;
        }
        return keepGoing();
      });
  if constexpr (!std::is_same_v<Scatter, std::nullptr_t>) {
    if (guide.mass > 0.) {
      guide.sample.weight = vec3(guide.mass * glm::dvec3(guide.sample.weight));
      out.radiance += shadeScatter(ss, clipped, guide.sample);
    }
  }
  return out;
}

} // namespace visrtx
