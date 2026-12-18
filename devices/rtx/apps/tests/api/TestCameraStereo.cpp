/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

// KHR_CAMERA_STEREO. The 'left'/'right' eyes are the base camera laterally
// offset by +-half the interpupillary distance along normalize(cross(dir,
// up)), with the view direction unchanged (parallel-axis stereo); a
// 'sideBySide'/'topBottom' render is, pixel for pixel, its two eyes' renders
// packed into half the frame. Both are exact invariants (not approximations)
// given the first sample of the first frame is pixel-centered for every
// camera, so this test asserts exact equality on the depth/primitiveId
// channels rather than comparing images approximately.

// anari_cpp
#define ANARI_EXTENSION_UTILITY_IMPL
#include <anari/anari_cpp/ext/std.h>
#include <anari/anari_cpp.hpp>
// VisRTX
#include <anari/ext/visrtx/makeVisRTXDevice.h>
// std
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using uvec2 = std::array<unsigned int, 2>;
using vec3 = std::array<float, 3>;

static int g_stereoModeWarnings = 0;

static void statusFunc(const void *,
    ANARIDevice,
    ANARIObject source,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *message)
{
  if (severity == ANARI_SEVERITY_FATAL_ERROR) {
    fprintf(stderr, "[FATAL][%p] %s\n", source, message);
    std::exit(1);
  } else if (severity == ANARI_SEVERITY_ERROR)
    fprintf(stderr, "[ERROR][%p] %s\n", source, message);
  else if (severity == ANARI_SEVERITY_WARNING
      && std::strstr(message, "'stereoMode'"))
    g_stereoModeWarnings++;
}

static constexpr unsigned IMAGE_W = 64;
static constexpr unsigned IMAGE_H = 48;

static constexpr vec3 CAM_POS = {0.f, 0.f, 5.f};
static constexpr vec3 CAM_DIR = {0.f, 0.f, -1.f};
static constexpr vec3 CAM_UP = {0.f, 1.f, 0.f};
static constexpr float CAM_FOVY = 0.8f;
static constexpr float CUSTOM_IPD = 0.2f; // exaggerated, to make parallax
                                           // between eyes easy to tell apart

static vec3 operator+(vec3 a, vec3 b)
{
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
static vec3 operator*(float s, vec3 a)
{
  return {s * a[0], s * a[1], s * a[2]};
}
static float dot(vec3 a, vec3 b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static vec3 cross(vec3 a, vec3 b)
{
  return {a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]};
}
static vec3 normalize(vec3 a)
{
  return (1.f / std::sqrt(dot(a, a))) * a;
}

// Matches Camera::populateBaseFrameData's 'eyeOffset' exactly: the right
// eye's offset from the base camera position, along the camera's right
// vector; the left eye uses its negation.
static vec3 rightEyeOffset(float interpupillaryDistance)
{
  return (0.5f * interpupillaryDistance) * normalize(cross(CAM_DIR, CAM_UP));
}

struct Image
{
  std::vector<float> depth;
  std::vector<unsigned> primID;
};

static anari::World makeWorld(ANARIDevice device)
{
  // Two spheres, offset from the view axis, close enough to the camera that
  // interpupillary parallax visibly shifts which pixels they cover.
  const std::array<vec3, 2> centers = {
      vec3{-0.8f, 0.f, 0.f}, vec3{0.8f, 0.3f, -1.f}};
  const std::array<float, 2> radii = {0.5f, 0.4f};

  auto geom = anari::newObject<anari::Geometry>(device, "sphere");
  anari::setParameterArray1D(
      device, geom, "vertex.position", centers.data(), centers.size());
  anari::setParameterArray1D(
      device, geom, "vertex.radius", radii.data(), radii.size());
  anari::commitParameters(device, geom);

  auto mat = anari::newObject<anari::Material>(device, "matte");
  anari::commitParameters(device, mat);

  auto surface = anari::newObject<anari::Surface>(device);
  anari::setAndReleaseParameter(device, surface, "geometry", geom);
  anari::setAndReleaseParameter(device, surface, "material", mat);
  anari::commitParameters(device, surface);

  auto world = anari::newObject<anari::World>(device);
  anari::setParameterArray1D(device, world, "surface", &surface, 1);
  anari::release(device, surface);
  anari::commitParameters(device, world);
  return world;
}

static Image render(
    ANARIDevice device, anari::World world, anari::Camera cam, uvec2 size)
{
  auto renderer = anari::newObject<anari::Renderer>(device, "debug");
  anari::setParameter(device, renderer, "pixelSamples", 1);
  anari::commitParameters(device, renderer);

  auto frame = anari::newObject<anari::Frame>(device);
  anari::setParameter(device, frame, "size", size);
  anari::setParameter(device, frame, "channel.depth", ANARI_FLOAT32);
  anari::setParameter(device, frame, "channel.primitiveId", ANARI_UINT32);
  anari::setParameter(device, frame, "world", world);
  anari::setParameter(device, frame, "camera", cam);
  anari::setAndReleaseParameter(device, frame, "renderer", renderer);
  anari::commitParameters(device, frame);

  // The first sample of the first frame is pixel-centered for every camera,
  // so this render is a deterministic function of the camera parameters.
  anari::render(device, frame);
  anari::wait(device, frame);

  const unsigned numPixels = size[0] * size[1];
  Image img;
  auto depth = anari::map<float>(device, frame, "channel.depth");
  img.depth.assign(depth.data, depth.data + numPixels);
  anari::unmap(device, frame, "channel.depth");
  auto ids = anari::map<uint32_t>(device, frame, "channel.primitiveId");
  img.primID.assign(ids.data, ids.data + numPixels);
  anari::unmap(device, frame, "channel.primitiveId");

  anari::release(device, frame);
  return img;
}

// 'aspect' is always the full (unsplit) stereo frame's aspect ratio, even
// when 'size' is a single eye's half-frame: matching the "squished
// side-by-side/top-bottom" convention, where each eye is rendered at the
// combined frame's field of view and then packed into half the pixels.
static anari::Camera makeCamera(ANARIDevice device,
    const char *stereoMode = nullptr,
    float interpupillaryDistance = -1.f,
    vec3 position = CAM_POS)
{
  auto cam = anari::newObject<anari::Camera>(device, "perspective");
  anari::setParameter(device, cam, "position", position);
  anari::setParameter(device, cam, "direction", CAM_DIR);
  anari::setParameter(device, cam, "up", CAM_UP);
  anari::setParameter(device, cam, "fovy", CAM_FOVY);
  anari::setParameter(device, cam, "aspect", IMAGE_W / float(IMAGE_H));
  if (stereoMode)
    anari::setParameter(device, cam, "stereoMode", stereoMode);
  if (interpupillaryDistance >= 0.f) {
    anari::setParameter(
        device, cam, "interpupillaryDistance", interpupillaryDistance);
  }
  return cam;
}

static bool check(const char *what, bool cond)
{
  printf("  %-60s %s\n", what, cond ? "ok" : "FAIL");
  return cond;
}

static bool imagesEqual(const Image &a, const Image &b)
{
  if (a.depth.size() != b.depth.size())
    return false;
  for (size_t i = 0; i < a.depth.size(); i++) {
    if (a.primID[i] != b.primID[i])
      return false;
    const float d0 = a.depth[i], d1 = b.depth[i];
    if (std::fabs(d0 - d1) > 1e-4f * std::fmax(1.f, std::fabs(d1)))
      return false;
  }
  return true;
}

// A single eye ('left'/'right') is exactly the base camera's 'position'
// offset by -+ rightEyeOffset(interpupillaryDistance).
static bool testSingleEye(ANARIDevice device, anari::World world)
{
  bool ok = true;
  for (const auto &eye :
      {std::pair{"left", -1.f}, std::pair{"right", 1.f}}) {
    auto stereoCam = makeCamera(device, eye.first, CUSTOM_IPD);
    anari::commitParameters(device, stereoCam);
    const Image stereoImg =
        render(device, world, stereoCam, {IMAGE_W, IMAGE_H});
    anari::release(device, stereoCam);

    const vec3 shiftedPos = CAM_POS + eye.second * rightEyeOffset(CUSTOM_IPD);
    auto refCam = makeCamera(device, /*stereoMode=*/nullptr, -1.f, shiftedPos);
    anari::commitParameters(device, refCam);
    const Image refImg = render(device, world, refCam, {IMAGE_W, IMAGE_H});
    anari::release(device, refCam);

    char what[128];
    std::snprintf(what,
        sizeof(what),
        "stereoMode '%s' == base camera shifted by its eye offset",
        eye.first);
    ok &= check(what, imagesEqual(stereoImg, refImg));
  }
  return ok;
}

// A split render's two halves are, pixel for pixel, independent half-frame
// renders of the corresponding single eye.
static bool testSplit(ANARIDevice device,
    anari::World world,
    const char *splitMode,
    bool splitAlongX)
{
  auto splitCam = makeCamera(device, splitMode, CUSTOM_IPD);
  anari::commitParameters(device, splitCam);
  const Image splitImg = render(device, world, splitCam, {IMAGE_W, IMAGE_H});
  anari::release(device, splitCam);

  const uvec2 eyeSize = splitAlongX ? uvec2{IMAGE_W / 2, IMAGE_H}
                                    : uvec2{IMAGE_W, IMAGE_H / 2};

  auto leftCam = makeCamera(device, "left", CUSTOM_IPD);
  anari::commitParameters(device, leftCam);
  const Image leftImg = render(device, world, leftCam, eyeSize);
  anari::release(device, leftCam);

  auto rightCam = makeCamera(device, "right", CUSTOM_IPD);
  anari::commitParameters(device, rightCam);
  const Image rightImg = render(device, world, rightCam, eyeSize);
  anari::release(device, rightCam);

  bool leftOk = true, rightOk = true;
  for (unsigned y = 0; y < IMAGE_H; y++) {
    for (unsigned x = 0; x < IMAGE_W; x++) {
      const unsigned splitAxis = splitAlongX ? x : y;
      const unsigned splitExtent = splitAlongX ? IMAGE_W : IMAGE_H;
      const bool isFirstHalf = splitAxis < splitExtent / 2;
      const unsigned ex = splitAlongX ? (isFirstHalf ? x : x - IMAGE_W / 2) : x;
      const unsigned ey = splitAlongX ? y : (isFirstHalf ? y : y - IMAGE_H / 2);
      const unsigned splitIdx = y * IMAGE_W + x;
      const unsigned eyeIdx = ey * eyeSize[0] + ex;
      const Image &ref = isFirstHalf ? leftImg : rightImg;
      if (splitImg.primID[splitIdx] != ref.primID[eyeIdx]
          || std::fabs(splitImg.depth[splitIdx] - ref.depth[eyeIdx])
              > 1e-4f * std::fmax(1.f, std::fabs(ref.depth[eyeIdx]))) {
        (isFirstHalf ? leftOk : rightOk) = false;
      }
    }
  }

  char what[128];
  std::snprintf(what,
      sizeof(what),
      "stereoMode '%s' first half == 'left' eye",
      splitMode);
  bool ok = check(what, leftOk);
  std::snprintf(what,
      sizeof(what),
      "stereoMode '%s' second half == 'right' eye",
      splitMode);
  ok &= check(what, rightOk);
  return ok;
}

static bool testNoneIsDefault(ANARIDevice device, anari::World world)
{
  auto noneCam = makeCamera(device, "none");
  anari::commitParameters(device, noneCam);
  const Image noneImg = render(device, world, noneCam, {IMAGE_W, IMAGE_H});
  anari::release(device, noneCam);

  auto unsetCam = makeCamera(device);
  anari::commitParameters(device, unsetCam);
  const Image unsetImg = render(device, world, unsetCam, {IMAGE_W, IMAGE_H});
  anari::release(device, unsetCam);

  return check(
      "stereoMode 'none' == unset stereoMode", imagesEqual(noneImg, unsetImg));
}

static bool testInvalidStereoModeWarnsAndFallsBack(
    ANARIDevice device, anari::World world)
{
  g_stereoModeWarnings = 0;
  auto badCam = makeCamera(device, "bogus");
  anari::commitParameters(device, badCam);
  const Image badImg = render(device, world, badCam, {IMAGE_W, IMAGE_H});
  anari::release(device, badCam);

  auto noneCam = makeCamera(device, "none");
  anari::commitParameters(device, noneCam);
  const Image noneImg = render(device, world, noneCam, {IMAGE_W, IMAGE_H});
  anari::release(device, noneCam);

  bool ok = check("invalid stereoMode warns", g_stereoModeWarnings > 0);
  ok &= check(
      "invalid stereoMode falls back to 'none'", imagesEqual(badImg, noneImg));
  return ok;
}

int main()
{
  auto device = makeVisRTXDevice(statusFunc);
  auto world = makeWorld(device);

  bool ok = true;
  ok &= testNoneIsDefault(device, world);
  ok &= testSingleEye(device, world);
  ok &= testSplit(device, world, "sideBySide", /*splitAlongX=*/true);
  ok &= testSplit(device, world, "topBottom", /*splitAlongX=*/false);
  ok &= testInvalidStereoModeWarnsAndFallsBack(device, world);

  anari::release(device, world);
  anari::release(device, device);

  if (!ok) {
    fprintf(stderr, "FAIL: camera stereo\n");
    return 1;
  }
  printf("camera stereo test passed\n");
  return 0;
}
