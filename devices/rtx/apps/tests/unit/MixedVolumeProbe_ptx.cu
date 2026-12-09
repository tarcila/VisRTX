// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "gpu/gpu_objects.h"

// Shared launch ABI. The host fixture includes only this portion of the probe.
namespace probe {
enum Kind : unsigned
{
  Miss,
  Surface,
  Volume
};
struct Result
{
  Kind kind{Miss};
  float t{-1.f};
  unsigned occurrence{~0u};
  visrtx::vec3 color{-1.f};
  float extinction{-1.f};
  unsigned streamTag{~0u};
  visrtx::vec3 normal{-1.f};
  unsigned binding{~0u};
};
struct SegmentMember
{
  visrtx::VolumeOccurrenceKey key;
  float lo, hi;
  bool mixed;
  unsigned replay;
};
struct IntervalOutput
{
  SegmentMember members[128];
  unsigned count;
  bool invalidHit;
};
struct AppearanceOutput
{
  visrtx::vec3 color{}, normal{}, radiance{};
  float alpha{}, depth{};
  unsigned object{~0u}, instance{~0u};
  uint64_t state{}, increment{}, expectedState{};
  float phase{}, connectionT{};
  unsigned connections{};
  double totalTau{}, memberTau{};
};
struct SecondaryOutput
{
  visrtx::vec3 factor;
  bool expectedDraws;
};
struct Params
{
  OptixTraversableHandle world;
  const visrtx::FrameGPUData *frame;
  const visrtx::VolumeGPUData *volume;
  Result *result;
  float originZ, limit;
  unsigned mask, rejectSurface, analytic, seed;
  bool quality;
  unsigned segment;
  IntervalOutput *intervals;
  float lower;
  bool tiny;
  AppearanceOutput *appearance;
  bool legacy;
  unsigned draws;
  SecondaryOutput *secondary;
  bool opaque, ao;
  bool prefix{}, unitLight{};
};
} // namespace probe

#ifdef __CUDACC__
#include "gpu/computeAO.h"
#include "gpu/populateHit.h"
#include "gpu/qualityEvent.h"
#include "gpu/renderer/shadowTransmittance.h"
#include "gpu/volumeAppearance.h"
#include "gpu/volumeIntervals.h"

using namespace visrtx;
using namespace probe;
extern "C" __constant__ Params probeParams;

VISRTX_GLOBAL void __closesthit__legacyVolume()
{
  ray::populateVolumeHit(ray::rayData<VolumeHit>());
}

// A triangle with prescribed RGB transmission isolates the shadow factor
// from the surface BSDF, light selection and camera accumulation.
VISRTX_GLOBAL void __anyhit__probeBlocker()
{
  auto &t = ray::rayData<vec3>();
  t *= probeParams.opaque ? vec3(0) : vec3(.8f, .5f, .25f);
  optixIgnoreIntersection();
}

VISRTX_GLOBAL void __raygen__secondaryProbe()
{
  unsigned i = optixGetLaunchIndex().x;
  ScreenSample ss{};
  ss.frameData = probeParams.frame;
  ss.shadowContribWeight = .25f;
  pcg_init(&ss.rs, i, 29);
  Ray r{{.25f, .25f, 0}, {0, 0, 1}, {0, probeParams.limit}};
  auto &out = probeParams.secondary[i];
  if (probeParams.ao) {
    SurfaceHit hit{};
    hit.hitpoint = r.org;
    hit.epsilon = 1.e-5f;
    hit.Ng = hit.Ns = r.dir;
    out.factor =
        vec3(computeAO(ss, r, hit, 10.f, 128, &surfaceShadowOcclusion));
  } else {
    auto expected = ss.rs;
    out.factor = probeParams.quality ? qualityShadowTransmittance(ss, r)
                                     : interactiveShadowTransmittance(ss, r);
    if (!probeParams.quality) {
      for (unsigned j = 0; j < probeParams.draws; ++j)
        pcg_uniform(&expected);
      out.expectedDraws = ss.rs.state == expected.state;
    }
  }
}

struct UnitLight
{
  AppearanceOutput &out;
  VISRTX_DEVICE bool enabled() const
  {
    return probeParams.unitLight;
  }
  VISRTX_DEVICE vec3 operator()(
      ScreenSample &, const Ray &, const VolumeScatterSample &s) const
  {
    ++out.connections;
    out.connectionT = s.t;
    return s.weight;
  }
};

VISRTX_GLOBAL void __raygen__appearanceProbe()
{
  ScreenSample ss{};
  ss.frameData = probeParams.frame;
  pcg_init(&ss.rs, 31, 29);
  Ray ray{{.25f, .25f, probeParams.originZ},
      {0, 0, 1},
      {probeParams.lower, probeParams.limit}};
  AppearanceOutput out{};
  auto stream = ss.rs;
  out.phase = pcg_uniform(&stream);
  stream = ss.rs;
  for (unsigned i = 0; i < probeParams.draws; ++i)
    pcg_uniform(&stream);
  out.expectedState = stream.state;
  if (probeParams.legacy) {
    VolumeMarchColors colors;
    out.depth = rayMarchAllVolumes(ss,
        ray,
        0,
        ray.t.upper,
        1.f,
        colors,
        out.alpha,
        nullptr,
        out.object,
        out.instance,
        &out.normal,
        nullptr);
    out.color = colors.appearance;
  } else {
    const auto result = probeParams.tiny
        ? marchAppearance<UnitLight, 1>(ss, ray, 1.f, true, UnitLight{out})
        : marchAppearance<UnitLight, 16>(ss, ray, 1.f, true, UnitLight{out});
    if (probeParams.prefix) {
      VolumeInterval list[1]; // exercise prefix reconstruction from replay
      detail::IntervalSource src{ss, ray, nullptr, 0};
      detail::collectIntervals(src, list);
      detail::AppearanceComponent c{
          src, ray.t.lower, ray.t.upper, 1.f, out.phase, false};
      const auto p = c.prefix(1.5, {2, 0}, false);
      out.totalTau = p.totalTau;
      out.memberTau = p.memberTau;
    }
    out.color = result.color;
    out.radiance = result.radiance;
    out.alpha = result.opacity;
    out.depth = result.depth;
    out.object = result.objID;
    out.instance = result.instID;
    out.normal = result.normal;
  }
  out.state = ss.rs.state;
  out.increment = ss.rs.inc;
  *probeParams.appearance = out;
}

VISRTX_GLOBAL void __raygen__intervalProbe()
{
  ScreenSample ss{};
  ss.frameData = probeParams.frame;
  Ray ray{{.25f, .25f, probeParams.originZ},
      {0, 0, 1},
      {probeParams.lower, probeParams.limit}};
  auto &out = *probeParams.intervals;
  out.count = 0;
  out.invalidHit = false;
  pcg_init(&ss.rs, 31, 29);
  auto expectedStream = ss.rs;
  auto visit =
      [&](bool mixed, float lo, float hi, const ActiveVolumes &active) {
        for (unsigned replay = 0; replay != 2; ++replay) {
          active.forEach([&](const VolumeInterval &v) {
            const auto &hit = v.hit;
            out.invalidHit |= !hit.foundHit || !hit.volume || !hit.instance
                || hit.localRay.org
                    != vec3(.25f, .25f, (probeParams.originZ - 1) * .5f)
                || hit.localRay.dir != vec3(0, 0, .5f)
                || hit.localRay.t.lower != lo || hit.localRay.t.upper != hi
                || v.key.placement != hit.instance->placement
                || v.key.binding != hit.instance->bindings->binding;
            if (out.count < 128)
              out.members[out.count] = {v.key, lo, hi, mixed, replay};
            ++out.count;
            // Only the visitor may advance the shading stream, also on replay.
            out.invalidHit |=
                pcg_uniform(&ss.rs) != pcg_uniform(&expectedStream);
          });
        }
        return true;
      };
  if (probeParams.tiny)
    forEachActiveSegment<1>(ss, ray, visit);
  else
    forEachActiveSegment<16>(ss, ray, visit);
  out.invalidHit |= expectedStream.state != ss.rs.state;
}

VISRTX_GLOBAL void __raygen__probe()
{
  *probeParams.result = Result{};
  if (probeParams.quality) {
    ScreenSample ss{};
    ss.frameData = probeParams.frame;
    ss.pixel = {3, 7};
    pcg_init(&ss.rs, 31, 29);
    const auto state = ss.rs.state;
    Ray ray{
        {.25f, .25f, probeParams.originZ}, {0, 0, 1}, {0, probeParams.limit}};
    const auto event = traceQualityEvent(ss,
        ray,
        probeParams.mask,
        qualitySegmentKey(probeParams.seed, probeParams.segment));
    if (event.kind == QualityEventKind::Volume) {
      const auto &v = event.volume;
      *probeParams.result = {Volume,
          v.depth,
          v.occurrence.placement,
          v.albedo,
          v.extinction,
          unsigned(state != ss.rs.state),
          v.normal,
          v.occurrence.binding};
    }
    return;
  }
  optixTrace(probeParams.world,
      make_float3(.25f, .25f, probeParams.originZ),
      make_float3(0.f, 0.f, 1.f),
      0.f,
      probeParams.limit,
      0.f,
      OptixVisibilityMask(probeParams.mask),
      OPTIX_RAY_FLAG_NONE,
      NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES,
      0,
      0);
}

VISRTX_GLOBAL void __miss__probe() {}

VISRTX_GLOBAL void __anyhit__surface()
{
  if (probeParams.rejectSurface)
    optixIgnoreIntersection();
}

VISRTX_GLOBAL void __closesthit__surface()
{
  Result r;
  r.kind = Surface;
  r.t = optixGetRayTmax();
  r.occurrence = optixGetInstanceId();
  *probeParams.result = r;
}

VISRTX_GLOBAL void __intersection__probe()
{
  // Axial fixture ray: the object-space direction preserves world ray t
  // through the nonuniform instance scale. Clip both ends of the local slab.
  const vec3 o = make_vec3(optixGetObjectRayOrigin());
  const vec3 d = make_vec3(optixGetObjectRayDirection());
  const float lo = fmaxf(optixGetRayTmin(), -o.z / d.z);
  const float hi = fminf(optixGetRayTmax(), (1.f - o.z) / d.z);
  if (!(lo < hi))
    return;

  const unsigned id = optixGetInstanceId();
  vec3 albedo(float(id), 0.f, 0.f), normal(0.f);
  float extinction = 1.f;
  unsigned tag = id;
  float t = (.5f - o.z) / d.z;
  if (!probeParams.analytic) {
    VolumeHit hit{};
    hit.localRay = {o, d, {lo, hi}};
    hit.volume = probeParams.volume;
    InstanceVolumeGPUData instance{};
    optixGetWorldToObjectTransformMatrix(&instance.worldToObject[0][0]);
    hit.instance = &instance;
    ScreenSample ss{};
    ss.frameData = probeParams.frame;
    pcg_init(&ss.rs, probeParams.seed, id);
    bool scattered = false;
    MdlVolumeSegmentSample segment;
    t = sampleDistanceVolume(ss, hit, albedo, extinction, scattered, segment, &normal);
    if (!scattered)
      return;
    tag = unsigned(ss.rs.state >> 32);
  }
  if (t < lo || t >= hi)
    return;
  optixReportIntersection(t,
      0,
      __float_as_uint(albedo.x),
      __float_as_uint(albedo.y),
      __float_as_uint(albedo.z),
      __float_as_uint(extinction),
      tag,
      __float_as_uint(normal.x),
      __float_as_uint(normal.y),
      __float_as_uint(normal.z));
}

VISRTX_GLOBAL void __closesthit__volume()
{
  *probeParams.result = {Volume,
      optixGetRayTmax(),
      optixGetInstanceId(),
      {__uint_as_float(optixGetAttribute_0()),
          __uint_as_float(optixGetAttribute_1()),
          __uint_as_float(optixGetAttribute_2())},
      __uint_as_float(optixGetAttribute_3()),
      optixGetAttribute_4(),
      {__uint_as_float(optixGetAttribute_5()),
          __uint_as_float(optixGetAttribute_6()),
          __uint_as_float(optixGetAttribute_7())}};
}
#endif
