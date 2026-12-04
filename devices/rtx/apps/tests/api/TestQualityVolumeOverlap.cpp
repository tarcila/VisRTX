// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include "RendererFogSupport.h"

#include <algorithm>
#include <limits>

namespace {
using namespace visrtx::fogtest;
constexpr Vec3 RED{1, 0, 0}, BLUE{0, 0, 1};
constexpr UVec2 DETECTOR{400, 250}; // 100,000 independent pixels at 1 spp
int failures{};

void check(bool ok, const char *label)
{
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", label);
    ++failures;
  }
}
void fraction(double observed, double expected, const char *label)
{
  printf("%s: observed %.6f expected %.6f\n", label, observed, expected);
  check(std::abs(observed - expected) <= .01, label);
}

enum class Profile
{
  Constant,
  Ramp,
  Split
};

anari::Instance slab(anari::Device d,
    unsigned id,
    Profile profile = Profile::Constant,
    bool repeatBinding = false)
{
  auto field = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  const int nz = profile == Profile::Split ? 3 : 2;
  auto a = anari::newArray3D(d, ANARI_FLOAT32, 2, 2, nz);
  {
    ArrayMapping<float> m(d, a);
    for (int i = 0; i < 4 * nz; ++i)
      m.data()[i] =
          profile == Profile::Split ? float(i / 4 != 1) : float(i / 4);
  }
  anari::setAndReleaseParameter(d, field, "data", a);
  anari::setParameter(d, field, "origin", Vec3{-1, -1, 0});
  anari::setParameter(d, field, "spacing", Vec3{2, 2, 1.f / (nz - 1)});
  anari::setParameter(
      d, field, "filter", profile == Profile::Split ? "nearest" : "linear");
  anari::commitParameters(d, field);
  auto v = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::setAndReleaseParameter(d, v, "value", field);
  anari::setParameter(d, v, "color", id == 1 ? RED : BLUE);
  anari::setParameter(d, v, "id", id);
  if (profile != Profile::Constant) {
    const float opacity[] = {profile == Profile::Ramp ? .2f : 0.f,
        profile == Profile::Ramp ? .8f : .5f};
    anari::setParameterArray1D(d, v, "opacity", opacity, 2);
  } else
    anari::setParameter(d, v, "opacity", id == 1 ? .5f : .75f);
  anari::commitParameters(d, v);
  auto g = anari::newObject<anari::Group>(d);
  const anari::Volume slots[] = {v, v};
  anari::setParameterArray1D(d, g, "volume", slots, repeatBinding ? 2 : 1);
  anari::release(d, v);
  anari::commitParameters(d, g);
  auto inst = anari::newObject<anari::Instance>(d, "transform");
  anari::setAndReleaseParameter(d, inst, "group", g);
  anari::setParameter(d, inst, "id", 10u + id);
  return inst;
}
void place(anari::Device d, anari::Instance i, float entry, float length)
{
  const float m[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, length, 0, 0, 0, entry, 1};
  anari::setParameter(d, i, "transform", ANARI_FLOAT32_MAT4, m);
  anari::commitParameters(d, i);
}

anari::Surface layer(anari::Device d, bool mirror)
{
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  const Vec3 positions[] = {
      {-1, -1, 1.5f}, {-1, 1, 1.5f}, {1, 1, 1.5f}, {1, -1, 1.5f}};
  anari::setParameterArray1D(d, g, "vertex.position", positions, 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "physicallyBased");
  anari::setParameter(d, m, "baseColor", Vec3{1, 1, 1});
  anari::setParameter(d, m, "roughness", .001f);
  anari::setParameter(d, m, "metallic", 1.f);
  anari::setParameter(d, m, "opacity", mirror ? 1.f : 0.f);
  anari::commitParameters(d, m);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "material", m);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::commitParameters(d, s);
  return s;
}

Image render(anari::Device d,
    anari::World w,
    float origin,
    UVec2 size,
    int depth = 1,
    Vec4 cutPlane = {})
{
  auto c = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, c, "position", Vec3{0, 0, origin});
  anari::setParameter(d, c, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, c, "up", Vec3{0, 1, 0});
  anari::setParameter(d, c, "height", .1f);
  anari::commitParameters(d, c);
  auto r = anari::newObject<anari::Renderer>(d, "quality");
  anari::setParameter(d, r, "maxRayDepth", depth);
  anari::setParameter(d, r, "pixelSamples", 1);
  anari::setParameter(d, r, "denoise", false);
  anari::setParameter(d, r, "cutPlane", cutPlane);
  anari::setParameter(d, r, "ambientRadiance", 0.f);
  anari::commitParameters(d, r);
  auto f = anari::newObject<anari::Frame>(d);
  const ObjectOwner owner(d, f);
  anari::setParameter(d, f, "size", size);
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, f, "channel.depth", ANARI_FLOAT32);
  for (auto n : {"channel.albedo", "channel.normal"})
    anari::setParameter(d, f, n, ANARI_FLOAT32_VEC3);
  for (auto n :
      {"channel.objectId", "channel.instanceId", "channel.primitiveId"})
    anari::setParameter(d, f, n, ANARI_UINT32);
  anari::setAndReleaseParameter(d, f, "camera", c);
  anari::setAndReleaseParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "world", w);
  anari::commitParameters(d, f);
  anari::render(d, f);
  anari::wait(d, f);
  return readImage(d, f, size);
}

// Depth samples along parallel rays. No lighting/shading quantity enters the
// survival statistic. Escapes to the detector in vacuum have unbounded depth.
template <typename Integral>
void survival(const char *label,
    const Image &image,
    float entry,
    float length,
    Integral opticalDepth)
{
  for (float f : {.25f, .5f, .75f, 1.f}) {
    const auto n = std::count_if(image.depth.begin(),
        image.depth.end(),
        [&](float t) { return t > entry + length * f; });
    printf("%s at %.2f: ", label, f);
    fraction(double(n) / image.depth.size(),
        std::exp(-opticalDepth(length * f)),
        "survival");
  }
}
void run(anari::Device d)
{
  auto a = slab(d, 1), b = slab(d, 2), ramp = slab(d, 2, Profile::Ramp);
  const ObjectOwner ao(d, a), bo(d, b), ro(d, ramp);
  place(d, a, 1, 1);
  place(d, b, 1, 1);
  place(d, ramp, 1, 1);
  auto w = anari::newObject<anari::World>(d);
  const ObjectOwner wo(d, w);
  auto bind = [&](std::initializer_list<anari::Instance> volumes) {
    anari::setParameterArray1D(
        d, w, "instance", volumes.begin(), volumes.size());
    anari::commitParameters(d, w);
  };
  const double redSigma = -std::log(.5), blueSigma = -std::log(.25);
  auto homogeneous = [&](float l) { return (redSigma + blueSigma) * l; };
  for (bool swap : {false, true}) {
    bind({swap ? b : a, swap ? a : b});
    survival(swap ? "swapped slabs" : "coextensive slabs",
        render(d, w, 0, DETECTOR),
        1,
        1,
        homogeneous);
    // Disjoint detector rows from the survival check. Stop on exactly the
    // 100,000th collision, not after a fixed number of launched rays.
    auto img = render(d, w, 0, {400, 600});
    unsigned red = 0, collisions = 0, bad = 0;
    for (size_t p = 100000; p < img.object.size() && collisions < 100000; ++p) {
      const unsigned id = img.object[p];
      if (id == ~0u)
        continue;
      ++collisions;
      red += id == 1;
      bad += (id != 1 && id != 2) || img.instance[p] != 10 + id
          || img.primitive[p] != id || img.albedo[p] != (id == 1 ? RED : BLUE)
          || img.normal[p][2] > -.99f
          || !(img.depth[p] >= 1 && img.depth[p] <= 2);
    }
    check(!bad, "winner depth, IDs, albedo and normal");
    check(collisions == 100000, "100,000 collision sample");
    fraction(
        red / 100000., redSigma / (redSigma + blueSigma), "conditional red ID");
  }
  // From the visible side the plane ends the camera segment at z=1.5;
  // surviving rays report the camera far limit, not the cut depth.
  const auto clipped = render(d, w, 0, DETECTOR, 1, {0, 0, -1, 1.5f});
  size_t escapes = 0, badDepth = 0;
  for (size_t i = 0; i < clipped.depth.size(); ++i) {
    if (clipped.object[i] == ~0u) {
      ++escapes;
      badDepth += clipped.depth[i] != std::numeric_limits<float>::max();
    } else
      badDepth += !(clipped.depth[i] >= 1 && clipped.depth[i] <= 1.5f);
  }
  check(!badDepth, "cut-plane collision and miss depths");
  fraction(double(escapes) / clipped.depth.size(), std::exp(-homogeneous(.5f)),
      "camera exit at cut plane");

  // Same transformed slab, clipped first exactly on its face then inside.
  place(d, b, 1.25f, .5f);
  for (float origin : {1.f, 1.5f}) {
    survival(origin == 1 ? "boundary origin" : "inside origin",
        render(d, w, origin, DETECTOR),
        0,
        2 - origin,
        [&](float l) {
          const float inner = std::max(
              0.f, std::min(origin + l, 1.75f) - std::max(origin, 1.25f));
          return redSigma * l + blueSigma * inner;
        });
  }
  // Positive control plus varying residual in a single macrocell. Integrate
  // sigma(z) = -log(.8-.6*z) along the slab.
  bind({a, ramp});
  survival("heterogeneous ramp", render(d, w, 0, DETECTOR), 1, 1, [&](float z) {
    const double q = .8 - .6 * z;
    return redSigma * z + z + (q * std::log(q) - .8 * std::log(.8)) / .6;
  });

  // Two bindings of the very same registry volume are distinct media. Each
  // binding has two supported pieces [0,.25] and [.75,1] separated by vacuum.
  auto split = slab(d, 1, Profile::Split, true);
  const ObjectOwner splitOwner(d, split);
  place(d, split, 1, 1);
  bind({split});
  survival("split support, two bindings",
      render(d, w, 0, DETECTOR),
      1,
      1,
      [&](float z) {
        return 2 * redSigma * (std::min(z, .25f) + std::max(0.f, z - .75f));
      });

  place(d, b, 1, 1);
  bind({a, b});
  auto light = anari::newObject<anari::Light>(d, "quad");
  const ObjectOwner lo(d, light);
  anari::setParameter(d, light, "edge1", Vec3{2, 0, 0});
  anari::setParameter(d, light, "edge2", Vec3{0, 2, 0});
  anari::setParameter(d, light, "side", "both");
  for (float z : {.5f, 1.5f, 2.5f}) {
    anari::setParameter(d, light, "position", Vec3{-1, -1, z});
    anari::commitParameters(d, light);
    anari::setParameterArray1D(d, w, "light", &light, 1);
    anari::commitParameters(d, w);
    auto img = render(d, w, 0, DETECTOR);
    unsigned proxies = 0, bad = 0;
    for (size_t p = 0; p < img.object.size(); ++p) {
      if (img.object[p] == ~0u) {
        ++proxies;
        bad += img.color[p][3] != 1.f || !(img.color[p][1] > 0);
      } else
        bad += img.depth[p] > z;
    }
    check(!bad, "proxy deposit or foreground collision");
    fraction(double(proxies) / img.object.size(),
        std::exp(-homogeneous(std::clamp(z - 1.f, 0.f, 1.f))),
        "proxy visibility");
  }

  // Both segments traverse half a slab. Reusing the first segment's random
  // stream on the second would give exp(-sigma/2) rather than exp(-sigma).
  // Green is carried only by unscattered paths: both media have zero green.
  for (bool mirror : {false, true}) {
    auto s = layer(d, mirror);
    const ObjectOwner so(d, s);
    anari::setParameterArray1D(d, w, "surface", &s, 1);
    anari::setParameter(
        d, light, "position", Vec3{-1, -1, mirror ? .5f : 2.5f});
    anari::setParameter(d, light, "visible", !mirror);
    anari::commitParameters(d, light);
    anari::unsetParameter(d, w, "instance");
    anari::commitParameters(d, w);
    auto green = [](const Image &image) {
      double total = 0;
      for (auto pixel : image.color)
        total += pixel[1];
      return total / image.color.size();
    };
    const double vacuum = green(render(d, w, 0, DETECTOR, 2));
    check(vacuum > 0, "visible endpoint in vacuum");
    bind({a, b});
    fraction(green(render(d, w, 0, DETECTOR, 2)) / vacuum,
        .125,
        mirror ? "indirect from inside overlap to hidden proxy"
               : "coverage pass-through to visible proxy");
    if (mirror) {
      // Primary enters the visible half-space at z=1.25, reaches the mirror
      // at 1.5 (.25 in medium). Legacy indirect volume rays are not clipped:
      // all .5 back to the slab face at z=1 attenuate the hidden proxy.
      fraction(green(render(d, w, 0, DETECTOR, 2, {0, 0, 1, -1.25f})) / vacuum,
          std::exp(-homogeneous(.75f)),
          "cut-plane camera entry and unclipped indirect volume");
    }
  }
}
} // namespace
int main()
{
  auto d = makeVisRTXDevice(exitOnErrorStatus);
  if (!d)
    return 1;
  const ObjectOwner owner(d, d);
  anari::commitParameters(d, d);
  run(d);
  return failures ? 1 : 0;
}
