// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu/volumeIntegration.h"

namespace visrtx::detail {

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
        &ss,
        &hit,
        t,
        normal,
        emission,
        bias);
  if (bias && hit.volume->type == VolumeType::PRINCIPLED)
    *bias = hit.volume->data.principled.anisotropy;
  const auto &field = getSpatialFieldData(*ss.frameData, hit.volume->field);
  return optixDirectCall<vec4>(uint32_t(field.samplerCallableIndex)
          + uint32_t(SpatialFieldSamplerEntryPoints::AppearanceSample),
      &field,
      &hit,
      t,
      normal);
}

VISRTX_DEVICE bool depositAppearanceEmission(
    const WorldGPUData &world, const VolumeHit &hit, bool skipRegistered)
{
  return hit.volume->type == VolumeType::MDL
      && !(skipRegistered && registeredVolumeEmitter(world, hit));
}

struct AppearanceCell
{
  double index{}, start{}, next{};
  float sampleT{}, bias{};
  vec4 sample{0.f}; // straight color/albedo, signed extinction
  vec3 source{0.f}; // independent emission, including in vacuum
};

// All sweep coordinates are world-ray distances relative to componentLo.
// Only the final callable lookup rounds the stratified position to float.
struct AppearanceLattice
{
  VolumeInterval run;
  double lo, hi, step;
  float phase;
  bool deposit;
  AppearanceCell cell{};

  VISRTX_DEVICE void seek(ScreenSample &ss, double t, bool needBias = false)
  {
    // Compute boundaries from the support and integer cell index, never by
    // repeatedly adding a floating-point step. At a rounded boundary the
    // quotient may select the preceding cell; use the same rounded edge as
    // the scheduler to resolve ownership on either side.
    cell = {};
    double &i = cell.index;
    i = floor((t - lo) / step);
    double start = fma(i, step, lo);
    if (start > t) {
      i -= 1.;
      start = fma(i, step, lo);
    }
    double end = fma(i + 1., step, lo);
    if (end <= t) {
      i += 1.;
      start = end;
      end = fma(i + 1., step, lo);
    }
    end = fmin(hi, end > t ? end : nextafter(t, hi));
    cell.start = start;
    cell.next = end;
    // Preserve an isolated jitter that lands inside the last partial cell.
    // If it falls beyond the support, stratify the remaining width instead.
    const double jitter = phase * fmin(step, hi - lo);
    const double width = end - start;
    const double offset =
        (start - lo) + (jitter < width ? jitter : phase * width);
    cell.sampleT = fminf(float(run.lo + offset), nextafterf(run.hi, run.lo));
    cell.sample = evaluateAppearance(ss,
        run.hit,
        cell.sampleT,
        nullptr,
        deposit ? &cell.source : nullptr,
        needBias ? &cell.bias : nullptr);
  }

  // A vacuum cell must not introduce a new quadrature, guide or early-stop
  // boundary in another medium. Cache the next contributing cell (if any).
  VISRTX_DEVICE bool seekNonEmpty(
      ScreenSample &ss, double t, bool needBias = false)
  {
    for (t = fmax(t, lo); t < hi; t = cell.next) {
      seek(ss, t, needBias);
      if (cell.sample.w != 0.f || cell.source != vec3(0.f))
        return true;
    }
    return false;
  }
};

struct OpticalGroup
{
  VolumeInterval first{};
  float hi{};
  bool mixed{};
};

struct AppearancePrefix
{
  double totalTau{}, memberTau{},
      otherTau{}; // never subtract two opaque prefixes
};

struct AppearanceComponent
{
  const IntervalSource &src;
  float lo, hi, inverseRate, phase;
  bool skipRegistered;

  template <typename Visitor>
  VISRTX_DEVICE void forEachLattice(Visitor &&visit) const
  {
    forEachOccurrenceRun(src, [&](const VolumeInterval &v) {
      // Every contributing run is wholly contained in its optical group.
      // Do not reintroduce a null bridge (possibly classified at the prior
      // isolated group's phase) when reconstructing the later group.
      if (v.lo < lo || v.hi > hi)
        return true;
      const auto &hit = v.hit;
      if (hit.volume->type == VolumeType::TF1D && !hit.volume->data.tf1d.tfTex
          && hit.volume->data.tf1d.uniformOpacity == 0.f)
        return true;
      double step = appearanceSpacing(hit, inverseRate);
      if (!(step > 0. && isfinite(step)))
        return true;
      if (volumeEvent(*hit.volume) == VolumeEvent::Scatter) {
        // As in the isolated physical march, tile the clipped support.
        const double length = double(v.hi) - v.lo;
        step = length / ceil(length / step);
      }
      AppearanceLattice lattice{v,
          double(v.lo) - lo,
          double(v.hi) - lo,
          step,
          phase,
          depositAppearanceEmission(src.ss.frameData->world, hit, skipRegistered)};
      return visit(lattice);
    });
  }

  // Find the first connected group of non-null runs. A null support can
  // bridge disjoint optical groups: each still needs its own isolated RNG.
  // Grow from the first contributor, considering only entries in each newly
  // covered range. For coextensive media two nonempty samples suffice.
  VISRTX_DEVICE OpticalGroup nextGroup(float cursor) const
  {
    OpticalGroup g;
    bool findFirst = true;
    float left = cursor, right = hi;
    for (;;) {
      forEachLattice([&](AppearanceLattice &v) {
        const auto &run = v.run;
        if (run.lo < left || run.lo >= right)
          return true;
        if (findFirst) {
          if (g.first.hit.foundHit && run.lo >= g.first.lo)
            return true;
        } else if (run.lo == g.first.lo && !(run.key < g.first.key)
            && !(g.first.key < run.key))
          return true;
        if (!v.seekNonEmpty(src.ss, v.lo))
          return true;
        if (findFirst) {
          g.first = run;
          g.hi = run.hi;
          return run.lo > cursor;
        }
        g.mixed = true;
        g.hi = fmaxf(g.hi, run.hi);
        return g.hi < hi;
      });
      if (findFirst) {
        if (!g.first.hit.foundHit)
          break;
        findFirst = false;
        left = g.first.lo;
      } else {
        if (g.hi <= right || g.hi == hi)
          break;
        left = right;
      }
      right = g.hi;
    }
    return g;
  }

  // A previous mixed group may have committed a different phase from the
  // next isolated march. In a prefix empty at the mixed phase, look for a
  // lone contributor at the *pending isolated* phase before skipping it.
  // Never integrate a genuinely mixed group using this alternate phase.
  VISRTX_DEVICE OpticalGroup nextGroup(float cursor, float isolatedPhase) const
  {
    const auto mixedPhaseGroup = nextGroup(cursor);
    if (phase != isolatedPhase) {
      AppearanceComponent gap = *this;
      gap.phase = isolatedPhase;
      if (mixedPhaseGroup.first.hit.foundHit)
        gap.hi = mixedPhaseGroup.first.lo;
      while (cursor < gap.hi) {
        const auto candidate = gap.nextGroup(cursor);
        if (!candidate.first.hit.foundHit)
          break;
        if (!candidate.mixed)
          return candidate;
        cursor = candidate.hi;
      }
    }
    return mixedPhaseGroup;
  }

  // Classify scattering independently of extinction/alpha and source. An
  // absorbing physical member still attenuates another member's proposal.
  // Stop at two: this selects a proposal, never a limit on integration.
  VISRTX_DEVICE int scatterers(VolumeInterval &first) const
  {
    int count = 0;
    forEachLattice([&](AppearanceLattice &v) {
      if (volumeEvent(*v.run.hit.volume) != VolumeEvent::Scatter)
        return true;
      // Keep the camera's emission validation: an invalid MDL source can
      // invalidate otherwise positive coefficients at the same position.
      for (double x = v.lo; x < v.hi; x = v.cell.next) {
        v.seek(src.ss, x);
        if (v.cell.sample.w > 0.f
            && glm::any(glm::greaterThan(vec3(v.cell.sample), vec3(0.f)))) {
          if (++count == 2)
            return false;
          first = v.run;
          break;
        }
      }
      return true;
    });
    return count;
  }

  // Prefix of the frozen *mixed* model at world ray t, including a
  // fractional last cell. Never re-clip the ray at t: doing that would
  // move the last coefficient sample. Independent of the lighting stream.
  VISRTX_DEVICE AppearancePrefix prefix(
      double t, VolumeOccurrenceKey member, bool hdrVolume) const
  {
    AppearancePrefix p;
    forEachLattice([&](AppearanceLattice &lattice) {
      const double stop = fmin(fmin(t, double(hi)) - lo, lattice.hi);
      double tau = 0.;
      for (double x = fmax(0., lattice.lo); x < stop; x = lattice.cell.next) {
        lattice.seek(src.ss, x);
        const float sigma = lattice.cell.sample.w;
        tau += hdrVolume && sigma < 0.f
            ? INFINITY
            : fabsf(sigma) * (fmin(stop, lattice.cell.next) - x);
      }
      p.totalTau += tau;
      if (!(member < lattice.run.key) && !(lattice.run.key < member))
        p.memberTau += tau;
      else
        p.otherTau += tau;
      return true;
    });
    return p;
  }
};

// Cache complete cursors only if the entire source fit. Otherwise reconstruct
// the very same cells, in the same key order, using no per-occurrence storage.
template <int Capacity>
struct AppearanceSweep
{
  const AppearanceComponent &component;
  AppearanceLattice cache[Capacity];
  int count{};

  VISRTX_DEVICE explicit AppearanceSweep(const AppearanceComponent &c)
      : component(c)
  {
    if (c.src.list)
      c.forEachLattice([&](AppearanceLattice &v) {
        cache[count++] = v;
        return true;
      });
  }

  template <typename Visitor>
  VISRTX_DEVICE double at(double t, bool needBias, Visitor &&visit)
  {
    double next = double(component.hi) - component.lo;
    auto inspect = [&](AppearanceLattice &v) {
      if (t >= v.hi)
        return true;
      if (t >= v.cell.next)
        v.seekNonEmpty(component.src.ss, t, needBias);
      if (v.cell.sample.w != 0.f || v.cell.source != vec3(0.f)) {
        if (t < v.cell.start)
          next = fmin(next, v.cell.start);
        else {
          next = fmin(next, v.cell.next);
          visit(v);
        }
      }
      return true;
    };
    if (component.src.list) {
      for (int i = 0; i < count; ++i)
        inspect(cache[i]);
    } else
      component.forEachLattice(inspect);
    return next;
  }
};

} // namespace visrtx::detail
