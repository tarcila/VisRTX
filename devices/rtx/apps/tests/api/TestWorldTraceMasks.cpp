// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include "RendererFogSupport.h"
#include "frame/Frame.h"

namespace {
using namespace visrtx::fogtest;

struct Builds
{
  int surfaces{}, volumes{}, proxies{}, world{};
} builds;

int failures{};
void check(bool ok, const char *label)
{
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", label);
    ++failures;
  }
}

void status(const void *user,
    ANARIDevice d,
    ANARIObject o,
    ANARIDataType type,
    ANARIStatusSeverity level,
    ANARIStatusCode code,
    const char *msg)
{
  exitOnErrorStatus(user, d, o, type, level, code, msg);
  if (strstr(msg, "Group building triangle BVH"))
    ++builds.surfaces;
  if (strstr(msg, "Group building volume BVH"))
    ++builds.volumes;
  if (strstr(msg, "instances (world TLAS)"))
    ++builds.world;
  if (strstr(msg, "World building light-proxy BLAS"))
    ++builds.proxies;
}

anari::Surface mirror(anari::Device d)
{
  const Vec3 verts[] = {{-1, -1, 3}, {-1, 1, 3}, {1, 1, 3}, {1, -1, 3}};
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  anari::setParameterArray1D(d, g, "vertex.position", verts, 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "physicallyBased");
  anari::setParameter(d, m, "roughness", 0.001f);
  anari::setParameter(d, m, "metallic", 1.f);
  anari::setParameter(d, m, "baseColor", Vec3{1, 1, 1});
  anari::commitParameters(d, m);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::setAndReleaseParameter(d, s, "material", m);
  anari::setParameter(d, s, "id", 23u);
  anari::commitParameters(d, s);
  return s;
}

anari::Volume slab(anari::Device d)
{
  auto field = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  auto a = anari::newArray3D(d, ANARI_FLOAT32, 3, 3, 3);
  {
    ArrayMapping<float> mapped(d, a);
    std::fill_n(mapped.data(), 27, 0.5f);
  }
  anari::setAndReleaseParameter(d, field, "data", a);
  anari::setParameter(d, field, "origin", Vec3{-1, -1, 4});
  anari::setParameter(d, field, "spacing", Vec3{1, 1, 0.5f});
  anari::commitParameters(d, field);
  auto v = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::setAndReleaseParameter(d, v, "value", field);
  anari::setParameter(d, v, "color", Vec3{1, 0, 0});
  anari::setParameter(d, v, "opacity", 0.5f);
  anari::setParameter(d, v, "id", 77u);
  anari::commitParameters(d, v);
  return v;
}

void place(anari::Device d, anari::Instance i, float x, float z)
{
  const float m[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, z, 1};
  anari::setParameter(d, i, "transform", ANARI_FLOAT32_MAT4, m);
  anari::commitParameters(d, i);
}

struct Assembly
{
  anari::Device d;
  anari::World w;
  anari::Group g;
  anari::Instance a, b;
  Assembly(anari::Device d,
      anari::Surface s,
      anari::Volume v,
      float z,
      anari::Light l);
  ~Assembly();
  void surface(anari::Surface s);
  void volume(anari::Volume v);
  void light(anari::Light l);
};

Assembly::Assembly(
    anari::Device d, anari::Surface s, anari::Volume v, float z, anari::Light l)
    : d(d)
{
  w = anari::newObject<anari::World>(d);
  g = anari::newObject<anari::Group>(d);
  surface(s);
  volume(v);
  a = anari::newObject<anari::Instance>(d, "transform");
  b = anari::newObject<anari::Instance>(d, "transform");
  anari::setParameter(d, a, "group", g);
  anari::setParameter(d, b, "group", g);
  anari::setParameter(d, a, "id", 11u);
  anari::setParameter(d, b, "id", 12u);
  place(d, a, 0, 0);
  place(d, b, 4, z);
  // Placement 0 has no GAS. Placement ordinals must not be volume-table
  // slots, TLAS record indices, or public IDs.
  auto emptyGroup = anari::newObject<anari::Group>(d);
  anari::commitParameters(d, emptyGroup);
  auto emptyPlacement = anari::newObject<anari::Instance>(d, "transform");
  const ObjectOwner owner(d, emptyPlacement);
  anari::setAndReleaseParameter(d, emptyPlacement, "group", emptyGroup);
  anari::commitParameters(d, emptyPlacement);
  const anari::Instance copies[] = {emptyPlacement, a, b};
  anari::setParameterArray1D(d, w, "instance", copies, 3);
  light(l);
}
Assembly::~Assembly()
{
  anari::release(d, w);
  anari::release(d, b);
  anari::release(d, a);
  anari::release(d, g);
}
void Assembly::surface(anari::Surface s)
{
  if (s)
    anari::setParameterArray1D(d, g, "surface", &s, 1);
  else
    anari::unsetParameter(d, g, "surface");
  anari::commitParameters(d, g);
}
void Assembly::volume(anari::Volume v)
{
  if (v) {
    const anari::Volume slots[] = {v, nullptr, v};
    anari::setParameterArray1D(d, g, "volume", slots, 3);
  } else
    anari::unsetParameter(d, g, "volume");
  anari::commitParameters(d, g);
}
void Assembly::light(anari::Light l)
{
  if (l)
    anari::setParameterArray1D(d, w, "light", &l, 1);
  else
    anari::unsetParameter(d, w, "light");
  anari::commitParameters(d, w);
}

struct Pixel
{
  Vec4 color;
  float depth;
  uint32_t object, instance;
  float sceneRadius;
};
// Private frame records: no public property or diagnostic AOV. Each copy
// references the same two GAS inputs and registry object, but a distinct key.
void checkPublished(anari::Frame frame)
{
  const auto &world = reinterpret_cast<visrtx::Frame *>(frame)->data().world;
  const bool nonempty = world.numSurfaceInstances || world.numVolumeInstances
      || world.numLightProxies;
  check(bool(world.worldTraversable) == nonempty,
      "published tracing handle vs content");
  if (!world.numVolumeInstances)
    return;
  if (world.numVolumeInstances != 2) {
    check(false, "two transformed copies of volume GAS");
    return;
  }
  std::array<visrtx::InstanceVolumeGPUData, 2> instances;
  if (cudaMemcpy(instances.data(),
          world.volumeInstances,
          sizeof(instances),
          cudaMemcpyDeviceToHost)
      != cudaSuccess) {
    check(false, "read published volume instances");
    return;
  }
  for (size_t n = 0; n < instances.size(); ++n) {
    check(instances[n].placement == n + 1, "logical placement ordinal");
    std::array<visrtx::VolumeBindingGPUData, 2> bindings;
    if (cudaMemcpy(bindings.data(),
            instances[n].bindings,
            sizeof(bindings),
            cudaMemcpyDeviceToHost)
        != cudaSuccess) {
      check(false, "read published volume bindings");
      return;
    }
    check(bindings[0].binding == 0 && bindings[1].binding == 2
            && bindings[0].volume == bindings[1].volume,
        "original group slots including skipped null slot");
  }
}
void configureFrame(anari::Device d,
    anari::Frame f,
    anari::World w,
    anari::Renderer r,
    anari::Camera c)
{
  anari::setParameter(d, f, "size", UVec2{1, 1});
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, f, "channel.depth", ANARI_FLOAT32);
  for (auto name : {"channel.objectId", "channel.instanceId"})
    anari::setParameter(d, f, name, ANARI_UINT32);
  anari::setParameter(d, f, "camera", c);
  anari::setParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "world", w);
  anari::commitParameters(d, f);
}
Pixel render(
    anari::Device d, anari::Frame f, anari::Renderer switchTo = nullptr)
{
  if (switchTo) {
    anari::setParameter(d, f, "renderer", switchTo);
    anari::commitParameters(d, f);
  }
  anari::render(d, f);
  anari::wait(d, f);
  checkPublished(f);
  return {channel<Vec4>(d, f, "channel.color", {1, 1})[0],
      channel<float>(d, f, "channel.depth", {1, 1})[0],
      channel<unsigned>(d, f, "channel.objectId", {1, 1})[0],
      channel<unsigned>(d, f, "channel.instanceId", {1, 1})[0],
      reinterpret_cast<visrtx::Frame *>(f)->data().world.sceneRadius};
}

void run(anari::Device d)
{
  auto s = mirror(d);
  const ObjectOwner so(d, s);
  auto v = slab(d);
  const ObjectOwner vo(d, v);
  auto l = anari::newObject<anari::Light>(d, "quad");
  const ObjectOwner lo(d, l);
  anari::setParameter(d, l, "position", Vec3{3, -1, 1});
  anari::setParameter(d, l, "edge1", Vec3{2, 0, 0});
  anari::setParameter(d, l, "edge2", Vec3{0, 2, 0});
  anari::setParameter(d, l, "side", "both");
  anari::setParameter(d, l, "intensity", 2.f);
  anari::commitParameters(d, l);
  auto c = anari::newObject<anari::Camera>(d, "orthographic");
  const ObjectOwner co(d, c);
  anari::setParameter(d, c, "position", Vec3{4, 0, 0});
  anari::setParameter(d, c, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, c, "up", Vec3{0, 1, 0});
  anari::setParameter(d, c, "height", 0.1f);
  anari::commitParameters(d, c);
  auto q = anari::newObject<anari::Renderer>(d, "quality");
  const ObjectOwner qo(d, q);
  auto i = anari::newObject<anari::Renderer>(d, "interactive");
  const ObjectOwner io(d, i);
  auto debug = anari::newObject<anari::Renderer>(d, "debug");
  const ObjectOwner deo(d, debug);
  anari::setParameter(d, debug, "method", "isvol");
  auto test = anari::newObject<anari::Renderer>(d, "test");
  const ObjectOwner testOwner(d, test);
  for (auto r : {q, i, debug, test}) {
    anari::setParameter(d, r, "denoise", false);
    anari::setParameter(d, r, "background", Vec4{});
    anari::setParameter(d, r, "ambientRadiance", 0.f);
    anari::commitParameters(d, r);
  }

  Assembly live(d, nullptr, nullptr, 1, nullptr);
  auto liveFrame = anari::newObject<anari::Frame>(d);
  const ObjectOwner liveFrameOwner(d, liveFrame);
  configureFrame(d, liveFrame, live.w, q, c);
  auto compare = [&](const char *stage,
                     anari::Surface surf,
                     anari::Volume vol,
                     float dz,
                     anari::Light light,
                     Builds expected) {
    fprintf(stderr, "[%s]\n", stage);
    builds = {};
    // The last renderer was Quality. Publish the world edit without touching
    // any frame parameter; recommitting the frame could mask a stale world.
    const auto afterWorldEdit = render(d, liveFrame);
    auto diag = render(d, liveFrame, debug);
    check(builds.surfaces == expected.surfaces,
        "unrelated or missing surface GAS build");
    check(builds.volumes == expected.volumes,
        "unrelated or missing volume GAS build");
    check(builds.proxies == expected.proxies,
        "unrelated or missing proxy GAS build");
    // The diagnostic renderer excludes all proxies and issues separate S and V
    // queries.
    check(diag.object
            == (surf      ? 23u
                    : vol ? 77u
                          : ~0u),
        "diagnostic object ID");
    check(
        diag.instance == (surf || vol ? 12u : ~0u), "transformed instance ID");
    if (surf || vol)
      check(std::abs(diag.depth - (dz + (surf ? 3.f : 4.f))) < 1e-4f,
          "transformed hit depth");
    std::array<float, 6> box;
    check(anariGetProperty(d,
              live.w,
              "bounds",
              ANARI_FLOAT32_BOX3,
              box.data(),
              sizeof(box),
              ANARI_WAIT),
        "query world bounds");
    const float nearContent = surf ? 3.f : 4.f;
    const float farContent = dz + (vol ? 5.f : 3.f);
    // Width 6 and height 2 over both transformed copies. A distant proxy
    // affects public bounds, never the illuminated extent for Light Pick.
    const float spanZ = farContent - nearContent;
    const float radius =
        surf || vol ? 0.5f * std::sqrt(40.f + spanZ * spanZ) : 1.f;
    check(std::abs(diag.sceneRadius - radius) < 1e-4f,
        "light-pick extent excludes proxies");
    if (!light && !surf && !vol)
      check(box[2] > box[5], "empty public bounds");
    else {
      check(std::abs(box[2] - (light ? 1.f : nearContent)) < 1e-3f,
          "public bounds include nearest content or proxy");
      check(std::abs(box[5] - (surf || vol ? farContent : 1.f)) < 1e-3f,
          "public bounds include farthest transformed content");
    }
    check(builds.world == 1, "one shared world build on update");
    const std::array<anari::Renderer, 6> renderers = {q, debug, test, q, i, q};
    std::array<Pixel, 6> actual;
    actual[0] = afterWorldEdit;
    actual[1] = diag;
    for (size_t n = 2; n < actual.size(); ++n)
      actual[n] = render(d, liveFrame, renderers[n]);
    // The Test estimator visualizes the camera direction, not the world.
    check(actual[2].color == Vec4{0, 0, 1, 1} && actual[2].object == ~0u
            && actual[2].instance == ~0u,
        "Test estimator ignores surfaces, volumes and proxies");
    check(builds.world == 1, "renderer switch did not rebuild world TLAS");
    // Build the oracle only after all live observations. Creating its objects
    // advances device-wide timestamps; it must not repair stale live state.
    Assembly fresh(d, surf, vol, dz, light);
    auto freshFrame = anari::newObject<anari::Frame>(d);
    const ObjectOwner freshFrameOwner(d, freshFrame);
    configureFrame(d, freshFrame, fresh.w, q, c);
    for (size_t n = 0; n < actual.size(); ++n) {
      const auto &p = actual[n];
      auto ref = render(d, freshFrame, n == 0 ? nullptr : renderers[n]);
      check(p.color == ref.color && p.depth == ref.depth
              && p.object == ref.object && p.instance == ref.instance,
          "updated vs freshly assembled world after renderer switch");
    }
    return actual.back();
  };
  compare("empty", nullptr, nullptr, 1, nullptr, {});
  live.surface(s);
  compare("surface only", s, nullptr, 1, nullptr, {1, 0, 0});
  live.volume(v);
  compare("mixed", s, v, 1, nullptr, {0, 1, 0});
  live.surface(nullptr);
  compare("duplicate volume bindings", nullptr, v, 1, nullptr, {});
  place(d, live.b, 4, 2);
  compare("transform", nullptr, v, 2, nullptr, {});
  live.light(l);
  compare("volume plus proxy", nullptr, v, 2, l, {0, 0, 1});
  live.volume(nullptr);
  auto visible = compare("proxy only", nullptr, nullptr, 2, l, {});
  check(visible.color[0] > 0.5f && visible.object == ~0u,
      "camera sees unpickable proxy");
  anari::setParameter(d, l, "visible", false);
  anari::commitParameters(d, l);
  auto hidden = compare("hidden proxy", nullptr, nullptr, 2, l, {});
  check(hidden.color == Vec4{}, "hidden proxy excluded from camera");
  live.surface(s);
  auto reflected =
      compare("hidden proxy in mirror", s, nullptr, 2, l, {1, 0, 0});
  check(reflected.color[0] > 0.1f && reflected.object == 23u,
      "hidden proxy still reached by mirror continuation");
  live.surface(nullptr);
  live.light(nullptr);
  compare("cleared", nullptr, nullptr, 2, nullptr, {});
}
} // namespace
int main()
{
  auto d = makeVisRTXDevice(status);
  if (!d)
    return 1;
  const ObjectOwner owner(d, d);
  anari::commitParameters(d, d);
  run(d);
  return failures ? 1 : 0;
}
