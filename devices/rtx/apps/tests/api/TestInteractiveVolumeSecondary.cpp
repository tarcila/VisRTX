// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include "RendererFogSupport.h"

namespace {
using namespace visrtx::fogtest;

anari::Surface plane(anari::Device d, float z, bool mirror)
{
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  const Vec3 positions[] = {{-2, -2, z}, {-2, 2, z}, {2, 2, z}, {2, -2, z}};
  anari::setParameterArray1D(d, g, "vertex.position", positions, 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(
      d, mirror ? "physicallyBased" : "matte");
  if (mirror) {
    anari::setParameter(d, m, "baseColor", Vec3{.5f, .5f, .5f});
    anari::setParameter(d, m, "metallic", 1.f);
    anari::setParameter(d, m, "roughness", .001f);
  } else
    anari::setParameter(d, m, "color", Vec3{0, 1, 0});
  anari::commitParameters(d, m);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "material", m);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::setParameter(d, s, "id", mirror ? 10u : 20u);
  anari::commitParameters(d, s);
  return s;
}

anari::Volume slab(
    anari::Device d, Vec3 color, float origin, float length = 1.f)
{
  constexpr int nz = 65;
  auto data = anari::newArray3D(d, ANARI_FLOAT32, 2, 2, nz);
  {
    ArrayMapping<float> a(d, data);
    for (int i = 0; i < 4 * nz; ++i)
      a.data()[i] = float(i / 4) / (nz - 1);
  }
  auto field = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  anari::setAndReleaseParameter(d, field, "data", data);
  anari::setParameter(d, field, "spacing", Vec3{4, 4, length / (nz - 1)});
  anari::setParameter(d, field, "origin", Vec3{-2, -2, origin});
  anari::commitParameters(d, field);
  auto v = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::setAndReleaseParameter(d, v, "value", field);
  anari::setParameter(d, v, "color", color);
  anari::setParameter(d, v, "opacity", .5f);
  anari::commitParameters(d, v);
  return v;
}

// A matte receiver has no reflection ray. With ambient disabled its only
// radiance comes from a delta light, so the ratio to vacuum measures the
// actual direct-shadow path (including the material transmission callable).
int checkShadows(anari::Device d,
    anari::Frame f,
    anari::World w,
    anari::Surface receiver,
    anari::Volume outer)
{
  auto white = anari::newObject<anari::Material>(d, "matte");
  anari::setParameter(d, white, "color", Vec3{1, 1, 1});
  anari::commitParameters(d, white);
  anari::setAndReleaseParameter(d, receiver, "material", white);
  anari::commitParameters(d, receiver);
  auto blocker = plane(d, .125f, false);
  const ObjectOwner bo(d, blocker);
  auto filter = anari::newObject<anari::Material>(d, "physicallyBased");
  const Vec3 tint{.8f, .5f, .25f};
  anari::setParameter(d, filter, "baseColor", tint);
  anari::setParameter(d, filter, "transmission", 1.f);
  anari::setParameter(d, filter, "metallic", 0.f);
  anari::commitParameters(d, filter);
  anari::setAndReleaseParameter(d, blocker, "material", filter);
  anari::commitParameters(d, blocker);
  auto nested = slab(d, {0, 0, 1}, -.75f, .5f);
  const ObjectOwner no(d, nested);
  const anari::Volume media[] = {outer, nested};
  const anari::Surface surfaces[] = {receiver, blocker};
  auto light = anari::newObject<anari::Light>(d, "point");
  const ObjectOwner lo(d, light);
  anari::setParameter(d, light, "intensity", 12.f);
  anari::setParameterArray1D(d, w, "light", &light, 1);
  int failures = 0;
  const UVec2 size{320, 320};
  auto mean = [&] {
    anari::commitParameters(d, w);
    anari::render(d, f);
    anari::wait(d, f);
    std::array<double, 3> result{};
    for (const auto &p : channel<Vec4>(d, f, "channel.color", size))
      for (int c = 0; c < 3; ++c)
        result[c] += p[c] / double(size[0] * size[1]);
    return result;
  };
  for (std::string mode : {"interactive", "quality"}) {
    auto r = anari::newObject<anari::Renderer>(d, mode.c_str());
    anari::setParameter(d, r, "ambientRadiance", 0.f);
    anari::setParameter(d, r, "denoise", false);
    if (mode == "interactive")
      anari::setParameter(d, r, "volumeSamplingRateShadows", 2.f);
    else {
      anari::setParameter(d, r, "maxRayDepth", 1);
      anari::setParameter(d, r, "fireflyFilterMode", "none");
    }
    anari::commitParameters(d, r);
    anari::setAndReleaseParameter(d, f, "renderer", r);
    anari::setParameter(d, f, "size", size);
    anari::commitParameters(d, f);
    for (float lightZ : {-.5f, -1.5f}) {
      anari::setParameter(d, light, "position", Vec3{0, 0, lightZ});
      anari::commitParameters(d, light);
      anari::unsetParameter(d, w, "volume");
      anari::setParameterArray1D(d, w, "surface", surfaces, 1);
      const auto vacuum = mean();
      anari::setParameterArray1D(d, w, "volume", media, 2);
      anari::setParameterArray1D(d, w, "surface", surfaces, 2);
      const auto actual = mean();
      const float volumeT = std::pow(.5f, lightZ == -.5f ? .75f : 1.5f);
      for (int c = 0; c < 3; ++c) {
        const double ratio = actual[c] / vacuum[c];
        if (!(vacuum[c] > 0 && std::abs(ratio - volumeT * tint[c]) <= .01)) {
          fprintf(stderr,
              "%s light z=%g channel %d: T=%g expected %g\n",
              mode.c_str(),
              lightZ,
              c,
              ratio,
              volumeT * tint[c]);
          ++failures;
        }
      }
    }
  }
  return failures;
}

int run(anari::Device d)
{
  // The camera at +.5 sees only the mirror at +1. The existing reflection
  // travels back through the camera and then through the media at [-1,0].
  auto mirror = plane(d, 1, true), wall = plane(d, -.5f, false);
  const ObjectOwner mo(d, mirror), wo(d, wall);
  auto red = slab(d, {1, 0, 0}, -1), blue = slab(d, {0, 0, 1}, -1);
  auto behind = slab(d, {0, 1, 0}, -3);
  const ObjectOwner ro(d, red), bo(d, blue), behindOwner(d, behind);
  const anari::Volume volumes[] = {red, blue, behind};
  const anari::Surface surfaces[] = {mirror, wall};
  const Vec3 green[] = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
  auto env = anari::newObject<anari::Light>(d, "hdri");
  const ObjectOwner eo(d, env);
  anari::setAndReleaseParameter(
      d, env, "radiance", anari::newArray2D(d, green, 2, 2));
  anari::setParameter(d, env, "visible", false);
  anari::commitParameters(d, env);
  auto proxy = anari::newObject<anari::Light>(d, "quad");
  const ObjectOwner po(d, proxy);
  anari::setParameter(d, proxy, "position", Vec3{-2, -2, -.5f});
  anari::setParameter(d, proxy, "edge1", Vec3{4, 0, 0});
  anari::setParameter(d, proxy, "edge2", Vec3{0, 4, 0});
  anari::setParameter(d, proxy, "side", "both");
  anari::setParameter(d, proxy, "visible", false);
  anari::setParameter(d, proxy, "color", Vec3{0, 1, 0});
  anari::commitParameters(d, proxy);
  auto w = anari::newObject<anari::World>(d);
  const ObjectOwner worldOwner(d, w);
  auto c = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, c, "position", Vec3{0, 0, .5f});
  anari::setParameter(d, c, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, c, "up", Vec3{0, 1, 0});
  anari::setParameter(d, c, "height", .01f);
  anari::commitParameters(d, c);
  auto r = anari::newObject<anari::Renderer>(d, "interactive");
  const ObjectOwner rendererOwner(d, r);
  anari::setParameter(d, r, "denoise", false);
  anari::setParameter(d, r, "volumeSamplingRate", 2.f);
  anari::setParameter(d, r, "ambientColor", Vec3{0, 1, 0});
  anari::setParameter(d, r, "ambientSamples", 0);
  auto f = anari::newObject<anari::Frame>(d);
  const ObjectOwner fo(d, f);
  anari::setAndReleaseParameter(d, f, "camera", c);
  anari::setParameter(d, f, "size", UVec2{1, 1});
  anari::setParameter(d, f, "world", w);
  anari::setParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, f, "channel.depth", ANARI_FLOAT32);
  anari::setParameter(d, f, "channel.objectId", ANARI_UINT32);
  anari::commitParameters(d, f);
  auto render = [&] {
    anari::commitParameters(d, w);
    anari::render(d, f);
    anari::wait(d, f);
    if (channel<unsigned>(d, f, "channel.objectId", {1, 1})[0] != 10u
        || std::abs(channel<float>(d, f, "channel.depth", {1, 1})[0] - .5f)
            > .0001f)
      throw std::runtime_error("reflection changed camera AOVs");
    return channel<Vec4>(d, f, "channel.color", {1, 1})[0];
  };
  int failures = 0;
  for (std::string endpoint : {"surface", "environment", "proxy"}) {
    const bool surface = endpoint == "surface",
               environment = endpoint == "environment";
    anari::setParameter(d, r, "ambientRadiance", surface ? .5f : 0.f);
    anari::commitParameters(d, r);
    anari::unsetParameter(d, w, "light");
    anari::unsetParameter(d, w, "volume");
    anari::setParameterArray1D(d, w, "surface", surfaces, 1);
    const float ambient = render()[1];
    if (surface)
      anari::setParameterArray1D(d, w, "surface", surfaces, 2);
    else
      anari::setParameterArray1D(d, w, "light", environment ? &env : &proxy, 1);
    const auto vacuum = render();
    // A third, green slab wholly behind each finite endpoint must be invisible.
    anari::setParameterArray1D(d, w, "volume", volumes, environment ? 2 : 3);
    const auto color = render();
    // Remove the camera surface's ambient term and divide by the normal-
    // incidence metallic bounce weight to test the *unweighted* composite.
    const float weight = .5f;
    const float transmission = environment ? .25f : .5f;
    const float endpointGreen = (vacuum[1] - ambient) / weight;
    const Vec3 expected{(1 - transmission) / 2,
        transmission * endpointGreen,
        (1 - transmission) / 2};
    bool ok = endpoint == "proxy" ? std::abs(endpointGreen) < .01f
                                  : endpointGreen > .01f;
    for (int k = 0; k < 3; ++k)
      ok &=
          std::abs((color[k] - (k == 1 ? ambient : 0.f)) / weight - expected[k])
          <= .01f;
    if (!ok) {
      fprintf(stderr,
          "%s: pixel %g,%g,%g; ambient %g, endpoint green %g, expected unweighted %g,%g,%g\n",
          endpoint.c_str(),
          color[0],
          color[1],
          color[2],
          ambient,
          endpointGreen,
          expected[0],
          expected[1],
          expected[2]);
      ++failures;
    }
  }
  return failures + checkShadows(d, f, w, mirror, red);
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(exitOnErrorStatus);
  if (!d)
    return 1;
  const ObjectOwner owner(d, d);
  anari::commitParameters(d, d);
  return run(d) ? 1 : 0;
}
