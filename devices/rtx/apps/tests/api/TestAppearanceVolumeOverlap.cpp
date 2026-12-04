// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include "RendererFogSupport.h"

#include <initializer_list>

namespace {
using namespace visrtx::fogtest;
constexpr Vec3 RED{1, 0, 0}, BLUE{0, 0, 1};

anari::Volume slab(anari::Device d, Vec3 color, float alpha, unsigned id)
{
  constexpr int nz = 65;
  auto a = anari::newArray3D(d, ANARI_FLOAT32, 2, 2, nz);
  {
    ArrayMapping<float> m(d, a);
    for (int i = 0; i < 4 * nz; ++i)
      m.data()[i] = float(i / 4) / (nz - 1);
  }
  auto f = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  anari::setAndReleaseParameter(d, f, "data", a);
  anari::setParameter(d, f, "origin", Vec3{-1, -1, 0});
  anari::setParameter(d, f, "spacing", Vec3{2, 2, 1.f / (nz - 1)});
  anari::commitParameters(d, f);
  auto v = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::setAndReleaseParameter(d, v, "value", f);
  anari::setParameter(d, v, "color", color);
  anari::setParameter(d, v, "opacity", alpha);
  anari::setParameter(d, v, "id", id);
  anari::commitParameters(d, v);
  return v;
}

anari::Instance place(anari::Device d,
    std::initializer_list<anari::Volume> slots,
    float entry,
    float length,
    unsigned id)
{
  auto g = anari::newObject<anari::Group>(d);
  anari::setParameterArray1D(d, g, "volume", slots.begin(), slots.size());
  anari::commitParameters(d, g);
  auto i = anari::newObject<anari::Instance>(d, "transform");
  anari::setAndReleaseParameter(d, i, "group", g);
  const float transform[] = {
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, length, 0, 0, 0, entry, 1};
  anari::setParameter(d, i, "transform", ANARI_FLOAT32_MAT4, transform);
  anari::setParameter(d, i, "id", id);
  anari::commitParameters(d, i);
  return i;
}

anari::Surface plane(anari::Device d, float opacity)
{
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  const Vec3 positions[] = {
      {-1, -1, 1.5f}, {-1, 1, 1.5f}, {1, 1, 1.5f}, {1, -1, 1.5f}};
  anari::setParameterArray1D(d, g, "vertex.position", positions, 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "matte");
  anari::setParameter(d, m, "color", Vec3{});
  anari::setParameter(d, m, "opacity", opacity);
  anari::commitParameters(d, m);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::setAndReleaseParameter(d, s, "material", m);
  anari::commitParameters(d, s);
  return s;
}

int run(anari::Device d, const char *renderer)
{
  auto red = slab(d, RED, .5f, 1), blue = slab(d, BLUE, .75f, 2);
  const ObjectOwner vr(d, red), vb(d, blue);
  auto a = place(d, {red}, 1, 1, 11), b = place(d, {blue}, 1, 1, 12);
  auto sameGroup = place(d, {red, blue}, 1, 1, 13);
  auto nested = place(d, {blue}, 1.25f, .5f, 14);
  auto disjoint = place(d, {blue}, 2.25f, 1, 15);
  auto partial = place(d, {blue}, 1.5f, 1, 16);
  const ObjectOwner ao(d, a), bo(d, b), so(d, sameGroup), no(d, nested),
      dio(d, disjoint), po(d, partial);
  auto w = anari::newObject<anari::World>(d);
  const ObjectOwner wo(d, w);
  auto c = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, c, "position", Vec3{});
  anari::setParameter(d, c, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, c, "up", Vec3{0, 1, 0});
  anari::setParameter(d, c, "height", .1f);
  anari::commitParameters(d, c);
  auto r = anari::newObject<anari::Renderer>(d, renderer);
  anari::setParameter(d, r, "volumeSamplingRate", 2.f); // 256 steps per slab
  anari::setParameter(d, r, "background", Vec4{});
  anari::setParameter(d, r, "denoise", false);
  anari::commitParameters(d, r);
  auto f = anari::newObject<anari::Frame>(d);
  const ObjectOwner fo(d, f);
  anari::setParameter(d, f, "size", UVec2{1, 1});
  anari::setParameter(d, f, "world", w);
  anari::setAndReleaseParameter(d, f, "camera", c);
  anari::setAndReleaseParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, f, "channel.objectId", ANARI_UINT32);
  anari::commitParameters(d, f);
  int failures = 0;
  auto check = [&](const char *label,
                   std::initializer_list<anari::Instance> instances,
                   float red,
                   float blue,
                   float alpha,
                   unsigned id) {
    anari::setParameterArray1D(
        d, w, "instance", instances.begin(), instances.size());
    anari::commitParameters(d, w);
    anari::render(d, f);
    anari::wait(d, f);
    const auto p = channel<Vec4>(d, f, "channel.color", {1, 1})[0];
    const auto object = channel<unsigned>(d, f, "channel.objectId", {1, 1})[0];
    const Vec4 expected{red, 0, blue, alpha};
    bool ok = object == id;
    for (int i = 0; i < 4; ++i)
      ok &= std::abs(p[i] - expected[i]) <= .01f;
    if (alpha == 0.f)
      ok &= p == Vec4{};
    else
      ok &= std::abs(p[0] / p[3] - red / alpha) <= .01f
          && std::abs(p[2] / p[3] - blue / alpha) <= .01f;
    if (!ok) {
      fprintf(stderr,
          "%s/%s: got (%g,%g,%g,%g) ID %u; expected (%g,0,%g,%g) ID %u\n",
          renderer,
          label,
          p[0],
          p[1],
          p[2],
          p[3],
          object,
          red,
          blue,
          alpha,
          id);
      ++failures;
    }
  };
  constexpr float alpha = .875f; // exp(-log(2)-log(4)) = 1/8
  check("coextensive", {a, b}, alpha / 3, 2 * alpha / 3, alpha, 2);
  check("swapped", {b, a}, alpha / 3, 2 * alpha / 3, alpha, 2);
  check("same group", {sameGroup}, alpha / 3, 2 * alpha / 3, alpha, 2);
  const float entering = std::pow(.5f, .25f);
  const float nestedBlue = entering * (1 - std::sqrt(.125f)) * 2 / 3;
  check("nested", {a, nested}, .75f - nestedBlue, nestedBlue, .75f, 1);
  const float partialRed =
      1 - std::sqrt(.5f) + std::sqrt(.5f) * (1 - std::sqrt(.125f)) / 3;
  check("partial", {a, partial}, partialRed, alpha - partialRed, alpha, 1);
  check("disjoint", {a, disjoint}, .5f, .375f, alpha, 1);
  auto transparent = plane(d, 0), opaque = plane(d, 1);
  const ObjectOwner to(d, transparent), oo(d, opaque);
  anari::setParameterArray1D(d, w, "surface", &transparent, 1);
  check("pass through", {a, b}, alpha / 3, 2 * alpha / 3, alpha, 2);
  anari::setParameterArray1D(d, w, "surface", &opaque, 1);
  const float half = 1 - std::sqrt(.125f);
  check("clipped by surface", {a, b}, half / 3, 2 * half / 3, 1, 2);
  anari::unsetParameter(d, w, "surface");
  auto light = anari::newObject<anari::Light>(d, "quad");
  const ObjectOwner lo(d, light);
  anari::setParameter(d, light, "position", Vec3{-1, -1, 1.5f});
  anari::setParameter(d, light, "edge1", Vec3{2, 0, 0});
  anari::setParameter(d, light, "edge2", Vec3{0, 2, 0});
  anari::setParameter(d, light, "color", RED);
  anari::setParameter(d, light, "intensity", 1.f);
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, w, "light", &light, 1);
  if (std::strcmp(renderer, "interactive") == 0)
    check("visible emitter inside overlap",
        {a, b},
        half / 3 + (1 - half),
        2 * half / 3,
        1,
        2);
  else
    check("ineligible emitter ignored",
        {a, b},
        alpha / 3,
        2 * alpha / 3,
        alpha,
        2);
  anari::unsetParameter(d, w, "light");
  anari::setParameter(d, red, "opacity", .002f);
  anari::setParameter(d, blue, "opacity", .003f);
  anari::commitParameters(d, red);
  anari::commitParameters(d, blue);
  check("below visibility threshold", {a, b}, 0, 0, 0, ~0u);
  return failures;
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(exitOnErrorStatus);
  if (!d)
    return 1;
  const ObjectOwner owner(d, d);
  anari::commitParameters(d, d);
  int failures = 0;
  for (auto renderer : {"fast", "interactive", "debug"})
    failures += run(d, renderer);
  return failures ? 1 : 0;
}
