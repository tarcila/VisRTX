// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <anari/anari_cpp.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "DeviceTestArray.h"

using vec2 = std::array<float, 2>;
using vec3 = std::array<float, 3>;
using vec4 = std::array<float, 4>;
using mat4 = std::array<float, 16>;
using uvec2 = std::array<unsigned int, 2>;

static bool deviceInputs = false;
static constexpr vec3 TILT_U{0.6f, 0.f, 0.8f};
static constexpr vec3 TILT_V{0.f, 0.6f, 0.8f};
static constexpr vec3 FLAT{0.f, 0.f, 1.f};
static constexpr mat4 SWAP_UV{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
static constexpr mat4 MIRROR_INSTANCE{
    -2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1};

static void statusFunc(const void *,
    ANARIDevice,
    ANARIObject,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *message)
{
  if (severity <= ANARI_SEVERITY_ERROR) {
    fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

struct GeometryCase
{
  bool quad{false};
  bool authored{false};
  bool bilinearUV{false};
  const mat4 *instance{nullptr};
};

static anari::Geometry makeGeometry(ANARIDevice d, const GeometryCase &c)
{
  // A unit XY patch. attribute0 is a decoy for the native normal samplers;
  // attribute1 follows XY and attribute2 has +U along +Y and +V along -X.
  const std::vector<vec3> p{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
  const std::vector<vec2> xy{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  const std::vector<vec2> yNegX{{0, 0}, {0, -1}, {1, -1}, {1, 0}};
  const std::vector<vec2> negYX{{0, 0}, {0, 1}, {-1, 1}, {-1, 0}};
  auto g = anari::newObject<anari::Geometry>(d, c.quad ? "quad" : "triangle");
  setTestArray(d, g, "vertex.position", p, deviceInputs, 1);
  setTestArray(
      d, g, "vertex.attribute0", c.bilinearUV ? xy : negYX, deviceInputs);
  // For triangles the vertex chart intentionally disagrees with its
  // face-varying override; use the same precedence as the sampler.
  if (c.quad) {
    setTestArray(d,
        g,
        "vertex.attribute1",
        c.bilinearUV ? std::vector<vec2>{{0, 0}, {1, 0}, {1, 2}, {0, 1}} : xy,
        deviceInputs);
  } else {
    const std::vector<std::array<unsigned int, 3>> indices{
        {0, 1, 2}, {0, 2, 3}};
    const std::vector<vec2> corners{xy[0], xy[1], xy[2], xy[0], xy[2], xy[3]};
    setTestArray(d, g, "primitive.index", indices, deviceInputs);
    setTestArray(d, g, "vertex.attribute1", negYX, deviceInputs);
    setTestArray(d, g, "faceVarying.attribute1", corners, deviceInputs);
  }
  setTestArray(d, g, "vertex.attribute2", yNegX, deviceInputs);
  setTestArray(
      d, g, "vertex.attribute3", std::vector<vec2>(4, {0, 0}), deviceInputs);
  if (c.authored) {
    const size_t count = c.quad ? 4 : 6;
    setTestArray(d,
        g,
        c.quad ? "vertex.tangent" : "faceVarying.tangent",
        std::vector<vec4>(count, {1, 0, 0, 1}),
        deviceInputs);
  }
  anari::commitParameters(d, g);
  return g;
}

static void setMap(ANARIDevice d,
    anari::Material m,
    const char *name,
    const char *attribute,
    const vec3 &sample,
    const mat4 *inTransform = nullptr)
{
  auto s = anari::newObject<anari::Sampler>(d, "image2D");
  anari::setParameter(d, s, "inAttribute", attribute);
  if (inTransform)
    anari::setParameter(
        d, s, "inTransform", ANARI_FLOAT32_MAT4, inTransform->data());
  anari::setParameterArray2D(d, s, "image", &sample, 1, 1);
  anari::commitParameters(d, s);
  anari::setAndReleaseParameter(d, m, name, s);
}

static vec3 render(ANARIDevice d,
    GeometryCase c,
    anari::Material material,
    vec2 point = {0.5f, 0.5f})
{
  auto surface = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, surface, "geometry", makeGeometry(d, c));
  anari::setParameter(d, surface, "material", material);
  anari::commitParameters(d, surface);
  auto world = anari::newObject<anari::World>(d);
  if (c.instance) {
    auto group = anari::newObject<anari::Group>(d);
    anari::setParameterArray1D(d, group, "surface", &surface, 1);
    anari::commitParameters(d, group);
    auto instance = anari::newObject<anari::Instance>(d, "transform");
    anari::setAndReleaseParameter(d, instance, "group", group);
    anari::setParameter(
        d, instance, "transform", ANARI_FLOAT32_MAT4, c.instance->data());
    anari::commitParameters(d, instance);
    anari::setParameterArray1D(d, world, "instance", &instance, 1);
    anari::release(d, instance);
  } else {
    anari::setParameterArray1D(d, world, "surface", &surface, 1);
  }
  anari::release(d, surface);
  auto light = anari::newObject<anari::Light>(d, "directional");
  anari::setParameter(d, light, "direction", vec3{-0.2f, -0.7f, -0.7f});
  anari::setParameter(d, light, "irradiance", 2.f);
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, world, "light", &light, 1);
  anari::release(d, light);
  anari::commitParameters(d, world);
  auto camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, camera, "position", vec3{point[0], point[1], 2.f});
  anari::setParameter(d, camera, "direction", vec3{0.f, 0.f, -1.f});
  anari::setParameter(d, camera, "height", 0.02f);
  anari::commitParameters(d, camera);
  auto renderer = anari::newObject<anari::Renderer>(d, "quality");
  anari::setParameter(d, renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, renderer, "pixelSamples", 16);
  anari::setParameter(d, renderer, "fireflyFilterMode", "none");
  anari::commitParameters(d, renderer);
  auto frame = anari::newObject<anari::Frame>(d);
  anari::setParameter(d, frame, "size", uvec2{16, 16});
  anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setAndReleaseParameter(d, frame, "world", world);
  anari::setAndReleaseParameter(d, frame, "camera", camera);
  anari::setAndReleaseParameter(d, frame, "renderer", renderer);
  anari::commitParameters(d, frame);
  anari::render(d, frame);
  anari::wait(d, frame);
  auto fb = anari::map<vec4>(d, frame, "channel.color");
  vec3 result{};
  for (unsigned int i = 0; i < fb.width * fb.height; ++i)
    for (int j = 0; j < 3; ++j)
      result[j] += fb.data[i][j] / float(fb.width * fb.height);
  anari::unmap(d, frame, "channel.color");
  anari::release(d, frame);
  return result;
}

static float difference(vec3 a, vec3 b)
{
  float result = 0.f;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      return INFINITY;
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

static bool expect(
    const char *label, vec3 actual, vec3 expected, float tolerance)
{
  const float error = difference(actual, expected);
  printf("%s: got (%g, %g, %g), expected (%g, %g, %g), max error %g%s\n",
      label,
      actual[0],
      actual[1],
      actual[2],
      expected[0],
      expected[1],
      expected[2],
      error,
      error <= tolerance ? "" : " (FAIL)");
  return error <= tolerance;
}

#ifndef VISRTX_TEST_PHYSICALLY_BASED_IS_MDL
static vec3 pbr(ANARIDevice d,
    GeometryCase geometry,
    const char *baseUV,
    const char *coatUV,
    vec3 baseNormal,
    vec3 coatNormal,
    float coat = 1.f,
    const mat4 *mapTransform = nullptr)
{
  auto m = anari::newObject<anari::Material>(d, "physicallyBased");
  anari::setParameter(d, m, "baseColor", vec3{0.3f, 0.4f, 0.5f});
  anari::setParameter(d, m, "roughness", 0.7f);
  anari::setParameter(d, m, "clearcoat", coat);
  anari::setParameter(d, m, "clearcoatRoughness", 0.37f);
  setMap(d, m, "normal", baseUV, baseNormal, mapTransform);
  if (coat > 0.f)
    setMap(d, m, "clearcoatNormal", coatUV, coatNormal);
  anari::commitParameters(d, m);
  const auto result = render(
      d, geometry, m, geometry.instance ? vec2{1, 1.5f} : vec2{0.5f, 0.5f});
  anari::release(d, m);
  return result;
}

static bool checkPBR(ANARIDevice d)
{
  bool ok = true;
  for (bool quad : {false, true}) {
    const GeometryCase fallback{quad, false};
    const GeometryCase authored{quad, true};
    const auto expected =
        pbr(d, authored, "attribute1", "attribute2", TILT_U, TILT_V);
    const auto wrongCoat =
        pbr(d, authored, "attribute1", "attribute1", TILT_U, TILT_U);
    const auto wrongBase =
        pbr(d, authored, "attribute1", "attribute2", FLAT, TILT_V);
    if (difference(expected, wrongCoat) < 0.002f
        || difference(expected, wrongBase) < 0.01f) {
      fprintf(stderr, "FAIL: test lighting does not distinguish both lobes\n");
      ok = false;
    }
    ok &= expect(quad ? "quad: independent base/coat UVs"
                      : "triangle: independent base/coat UVs",
        pbr(d, fallback, "attribute1", "attribute2", TILT_U, TILT_U),
        expected,
        0.0015f);
    ok &= expect("authored tangents override both UV sets",
        pbr(d, authored, "attribute2", "attribute2", TILT_U, TILT_U),
        wrongCoat,
        0.0015f);
  }
  const GeometryCase fallback{};
  const GeometryCase authored{false, true};
  const auto xTilt = pbr(d, authored, "attribute1", nullptr, TILT_U, FLAT, 0.f);
  const auto yTilt = pbr(d, authored, "attribute1", nullptr, TILT_V, FLAT, 0.f);
  ok &= expect("sampler UV swap rotates a derived frame",
      pbr(d, fallback, "attribute1", nullptr, TILT_U, FLAT, 0.f, &SWAP_UV),
      yTilt,
      0.0015f);
  ok &= expect("sampler UV swap leaves authored frame alone",
      pbr(d, authored, "attribute1", nullptr, TILT_U, FLAT, 0.f, &SWAP_UV),
      xTilt,
      0.0015f);
  ok &= expect("missing chart falls back to the XY basis",
      pbr(d, fallback, "color", nullptr, TILT_U, FLAT, 0.f),
      xTilt,
      0.0015f);
  ok &= expect("collapsed chart falls back to the XY basis",
      pbr(d, fallback, "attribute3", nullptr, TILT_U, FLAT, 0.f),
      xTilt,
      0.0015f);
  ok &= expect("mirrored nonuniform instance",
      pbr(d,
          {false, false, false, &MIRROR_INSTANCE},
          "attribute1",
          nullptr,
          TILT_U,
          FLAT,
          0.f),
      pbr(d,
          {false, true, false, &MIRROR_INSTANCE},
          "attribute1",
          nullptr,
          TILT_U,
          FLAT,
          0.f),
      0.0015f);
  return ok;
}
#endif

#ifdef VISRTX_TEST_MDL_TANGENT_SPACES
static bool checkMDL(ANARIDevice d)
{
  // Slot 3 has constant UVs and must retain the base XY frame. Encode the
  // axes as RGB so a single MDL material and launch probe multiple slots.
  const char *source = R"mdl(mdl 1.7;
import ::df::*;
import ::state::*;
export material main() = let {
  float3 t0 = state::texture_tangent_u(0);
  float3 t1 = state::texture_tangent_u(1);
  float3 b3 = state::texture_tangent_v(3);
  color rgb = color(0.5 + 0.25*t0.y, 0.5 + 0.25*t1.y, 0.5 + 0.25*b3.y);
} in material(surface: material_surface(
  scattering: df::diffuse_reflection_bsdf(tint: color(0)),
  emission: material_emission(emission: df::diffuse_edf(),
      intensity: rgb * 3.14159265)));
)mdl";
  auto m = anari::newObject<anari::Material>(d, "mdl");
  anari::setParameter(d, m, "sourceType", "code");
  anari::setParameter(d, m, "source", source);
  anari::setParameter(d, m, "materialName", "main");
  anari::commitParameters(d, m);
  bool ok = expect("MDL resolves separate texture spaces",
      render(d, {}, m),
      {0.25f, 0.5f, 0.75f},
      0.004f);
  ok &= expect("MDL authored tangent takes precedence",
      render(d, {false, true}, m),
      {0.5f, 0.5f, 0.75f},
      0.004f);
  for (const vec2 point : {vec2{0.2f, 0.65f}, vec2{0.8f, 0.55f}}) {
    const float slope = -point[1] / (1.f + point[0]);
    const float ty = slope / std::sqrt(1.f + slope * slope);
    ok &= expect("quad: bilinear chart derivative",
        render(d, {true, false, true}, m, point),
        {0.5f, 0.5f + 0.25f * ty, 0.75f},
        0.004f);
  }
  anari::release(d, m);
  return ok;
}
#endif

int main(int argc, char **)
{
  deviceInputs = argc > 1;
  const auto d = makeVisRTXDevice(statusFunc);
  bool ok = true;
#ifndef VISRTX_TEST_PHYSICALLY_BASED_IS_MDL
  ok &= checkPBR(d);
#endif
#ifdef VISRTX_TEST_MDL_TANGENT_SPACES
  ok &= checkMDL(d);
#endif
  anari::release(d, d);
  return ok ? 0 : 1;
}
