// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include "VolumeOverlapFixture.h"

#include <initializer_list>

namespace {
using namespace visrtx::fogtest;
constexpr Vec3 RED{1, 0, 0}, BLUE{0, 0, 1};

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
                   unsigned id,
                   float tolerance = .01f,
                   float green = 0.f) {
    anari::setParameterArray1D(
        d, w, "instance", instances.begin(), instances.size());
    anari::commitParameters(d, w);
    anari::render(d, f);
    anari::wait(d, f);
    const auto p = channel<Vec4>(d, f, "channel.color", {1, 1})[0];
    const auto object = channel<unsigned>(d, f, "channel.objectId", {1, 1})[0];
    const Vec4 expected{red, green, blue, alpha};
    bool ok = object == id;
    for (int i = 0; i < 4; ++i)
      ok &= std::abs(p[i] - expected[i]) <= tolerance;
    if (alpha == 0.f)
      ok &= p == Vec4{};
    else
      ok &= std::abs(p[0] / p[3] - red / alpha) <= .01f
          && std::abs(p[2] / p[3] - blue / alpha) <= .01f;
    if (!ok) {
      fprintf(stderr,
          "%s/%s: got (%g,%g,%g,%g) ID %u; expected (%g,%g,%g,%g) ID %u\n",
          renderer,
          label,
          p[0],
          p[1],
          p[2],
          p[3],
          object,
          red,
          green,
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
  if (std::strcmp(renderer, "interactive") == 0) {
    // Faint Interactive TF appearance contributes below the first-hit
    // metadata threshold, regardless of whether the world has an emitter.
    const float redSigma = -std::log1p(-.002f);
    const float blueSigma = -std::log1p(-.003f);
    const float total = -std::expm1(-(redSigma + blueSigma));
    const float redShare = redSigma / (redSigma + blueSigma);
    check("below first-hit threshold",
        {a, b}, total * redShare, total * (1 - redShare), total, ~0u, .00002f);
  } else {
    check("below first-hit threshold", {a, b}, 0, 0, 0, ~0u);
  }
  // Twelve unit slabs exceed the inline capacity. Saturation would hide
  // dropped or duplicated reports, so use a dilute red/blue mixture.
  anari::setParameter(d, red, "opacity", .04f);
  anari::setParameter(d, blue, "opacity", .08f);
  anari::commitParameters(d, red);
  anari::commitParameters(d, blue);
  auto many = place(d,
      {red, blue, red, blue, red, blue, red, blue, red, blue, red, blue},
      1,
      1,
      17);
  const ObjectOwner manyOwner(d, many);
  const float total = 1 - std::pow(.96f * .92f, 6);
  const float redShare = std::log(.96f) / (std::log(.96f) + std::log(.92f));
  check("dense replay",
      {many},
      total * redShare,
      total * (1 - redShare),
      total,
      2);
  // Extinction rates .5, 1, 1.5 over a unit of shared world distance.
  auto green = slab(d, Vec3{0, 1, 0}, -std::expm1(-1.f), 3);
  const ObjectOwner greenOwner(d, green);
  anari::setParameter(d, red, "opacity", -std::expm1(-.5f));
  anari::setParameter(d, blue, "opacity", -std::expm1(-1.5f));
  anari::commitParameters(d, red);
  anari::commitParameters(d, blue);
  auto rgb = place(d, {red, green, blue}, 1, 1, 18);
  auto bgr = place(d, {blue, green, red}, 1, 1, 19);
  const ObjectOwner rgbOwner(d, rgb), bgrOwner(d, bgr);
  const float coverage = -std::expm1(-3.f);
  for (auto bindingOrder : {rgb, bgr})
    check("three media", {bindingOrder}, coverage / 6, coverage / 2,
        coverage, 2, .002f, coverage / 3);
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
