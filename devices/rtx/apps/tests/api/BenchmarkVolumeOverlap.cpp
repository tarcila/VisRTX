// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "VolumeOverlapFixture.h"
#include "frame/Frame.h"

#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <chrono>
#include <iostream>

// Manual benchmark: build against the private headers of the device being
// measured. Only --parity is public-API-only and can load either revision.
namespace {
using namespace visrtx::fogtest;
using Clock = std::chrono::steady_clock;
constexpr UVec2 SIZE{32, 32};
struct Builds
{
  unsigned surface{}, volume{}, proxy{}, world{};
};
Builds builds;

void status(const void *user,
    ANARIDevice d,
    ANARIObject o,
    ANARIDataType type,
    ANARIStatusSeverity level,
    ANARIStatusCode code,
    const char *msg)
{
  exitOnErrorStatus(user, d, o, type, level, code, msg);
  if (strstr(msg, "Group building volume BVH"))
    ++builds.volume;
  else if (strstr(msg, "Group building ") && strstr(msg, " BVH"))
    ++builds.surface;
  if (strstr(msg, "World building light-proxy BLAS"))
    ++builds.proxy;
  if (strstr(msg, "World building ") && strstr(msg, " BVH over ")
      && !strstr(msg, " BVH over 0 instances"))
    ++builds.world;
}

void require(bool ok, const char *what)
{
  if (!ok)
    throw std::runtime_error(what);
}

// Select the published handle(s) at compile time, also for a control build
// against the pre-migration headers. No public device property is needed.
template <typename W>
auto handles(const W &w, int)
    -> decltype(w.worldTraversable, std::array<OptixTraversableHandle, 2>{})
{
  return {w.worldTraversable, 0};
}
template <typename W>
auto handles(const W &w, long)
    -> decltype(w.surfacesTraversable, std::array<OptixTraversableHandle, 2>{})
{
  return {w.surfacesTraversable, w.volumesTraversable};
}

uint64_t tlasBytes(anari::Frame frame)
{
  auto *f = reinterpret_cast<visrtx::Frame *>(frame);
  auto *state = f->deviceState();
  visrtx::DeviceBuffer result;
  require(
      result.tryReserve(sizeof(uint64_t)) == cudaSuccess, "TLAS size buffer");
  uint64_t total{};
  for (auto h : handles(f->data().world, 0)) {
    if (!h)
      continue;
    OptixAccelEmitDesc property{};
    property.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    property.result = reinterpret_cast<CUdeviceptr>(result.ptr());
    auto code = optixAccelEmitProperty(
        state->optixContext, state->stream, h, &property);
    require(code == OPTIX_SUCCESS, optixGetErrorName(code));
    uint64_t bytes{};
    require(cudaMemcpyAsync(&bytes,
                result.ptr(),
                sizeof(bytes),
                cudaMemcpyDeviceToHost,
                state->stream)
                == cudaSuccess
            && cudaStreamSynchronize(state->stream) == cudaSuccess && bytes > 0,
        "read compacted TLAS size");
    total += bytes;
  }
  require(total != 0, "no published TLAS");
  return total;
}

void dumpPixels(anari::Device d,
    anari::Frame f,
    const std::string &scene,
    const std::string &renderer)
{
  const auto rgba = channel<Vec4>(d, f, "channel.color", SIZE);
  const auto depth = channel<float>(d, f, "channel.depth", SIZE);
  const auto object = channel<unsigned>(d, f, "channel.objectId", SIZE);
  const auto instance = channel<unsigned>(d, f, "channel.instanceId", SIZE);
  for (size_t p = 0; p < rgba.size(); ++p) {
    std::cout << "scene=" << scene << " renderer=" << renderer << " pixel=" << p
              << std::hexfloat << " rgba=" << rgba[p][0] << ',' << rgba[p][1]
              << ',' << rgba[p][2] << ',' << rgba[p][3] << " depth=" << depth[p]
              << " object=" << object[p] << " instance=" << instance[p] << '\n';
  }
}

void run(anari::Device d,
    const std::string &scene,
    const std::string &subtype,
    bool parity)
{
  auto s = plane(d, 1);
  anari::setParameter(d, s, "id", 23u);
  anari::commitParameters(d, s);
  auto g = anari::newObject<anari::Group>(d);
  anari::setParameterArray1D(d, g, "surface", &s, 1);
  anari::release(d, s);
  anari::commitParameters(d, g);
  auto surface = anari::newObject<anari::Instance>(d, "transform");
  const ObjectOwner so(d, surface);
  anari::setAndReleaseParameter(d, surface, "group", g);
  anari::setParameter(d, surface, "id", 10u);
  transform(d, surface, 0, 3, 1);
  auto w = anari::newObject<anari::World>(d);
  const ObjectOwner wo(d, w);
  std::vector<anari::Instance> instances{surface};
  if (scene != "none") {
    auto red = slab(d, {1, 0, 0}, .04f, 1);
    auto blue = slab(d, {0, 0, 1}, .08f, 2);
    const ObjectOwner ro(d, red), bo(d, blue);
    instances.push_back(place(d, {red}, 1, 1, 11));
    const int count = scene == "heavy" ? 12 : (scene == "single" ? 1 : 2);
    for (int n = 1; n < count; ++n)
      instances.push_back(place(d,
          {n % 2 ? blue : red},
          scene == "disjoint"     ? 2.25f
              : scene == "nested" ? 1.25f
                                  : 1.f,
          scene == "nested" ? .5f : 1.f,
          11 + n));
  }
  anari::setParameterArray1D(
      d, w, "instance", instances.data(), instances.size());
  for (size_t n = 1; n < instances.size(); ++n)
    anari::release(d, instances[n]); // retained by world's array
  anari::commitParameters(d, w);
  auto camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, camera, "position", Vec3{});
  anari::setParameter(d, camera, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, camera, "up", Vec3{0, 1, 0});
  anari::setParameter(d, camera, "height", .1f);
  anari::commitParameters(d, camera);
  auto r = anari::newObject<anari::Renderer>(
      d, subtype == "isvol" ? "debug" : subtype.c_str());
  if (subtype == "isvol")
    anari::setParameter(d, r, "method", "isvol");
  anari::setParameter(d, r, "denoise", false);
  anari::setParameter(d, r, "pixelSamples", 1);
  anari::setParameter(d, r, "volumeSamplingRate", .125f);
  anari::setParameter(d, r, "background", Vec4{});
  anari::commitParameters(d, r);
  auto f = anari::newObject<anari::Frame>(d);
  const ObjectOwner fo(d, f);
  anari::setParameter(d, f, "size", SIZE);
  anari::setParameter(d, f, "world", w);
  anari::setAndReleaseParameter(d, f, "camera", camera);
  anari::setAndReleaseParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  if (parity) {
    anari::setParameter(d, f, "channel.depth", ANARI_FLOAT32);
    anari::setParameter(d, f, "channel.objectId", ANARI_UINT32);
    anari::setParameter(d, f, "channel.instanceId", ANARI_UINT32);
  }
  anari::commitParameters(d, f);
  auto render = [&] {
    anari::render(d, f);
    anari::wait(d, f);
  };
  render(); // initialization, BLAS builds and pipeline compilation not timed
  if (parity) {
    dumpPixels(d, f, scene, subtype);
    return;
  }
  render(); // consume the initial world's deferred accumulation reset
  int warmSamples{};
  require(
      anari::getProperty(d, f, "numSamples", warmSamples) && warmSamples >= 1,
      "warmup produced no sample");
  const auto initialStorage = tlasBytes(f);
  for (std::string phase : {"static", "surface", "volume"}) {
    if (phase == "volume" && scene == "none")
      continue; // no volume to move, not a zero-cost measurement
    for (int n = 0; n < 11; ++n) {
      builds = {};
      auto start = Clock::now();
      if (phase == "static") {
        render();
      } else {
        const bool surf = phase == "surface";
        transform(d,
            surf ? surface : instances[1],
            n % 2 ? 0.f : .125f,
            surf ? 3.f : 1.f,
            1);
        std::array<float, 6> bounds{};
        require(anariGetProperty(d,
                    w,
                    "bounds",
                    ANARI_FLOAT32_BOX3,
                    bounds.data(),
                    sizeof(bounds),
                    ANARI_WAIT)
                && bounds[2] <= bounds[5],
            "world readiness");
      }
      const double ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count();
      const auto timedBuilds = builds;
      require((timedBuilds.world == 0) == (phase == "static"),
          "unexpected world build count for phase");
      auto storage = initialStorage;
      if (phase == "static") {
        int samples{};
        require(
            anari::getProperty(d, f, "numSamples", samples), "read numSamples");
        if (samples != warmSamples + n + 1) {
          std::cerr << scene << '/' << subtype << ": expected "
                    << warmSamples + n + 1 << " samples, got " << samples
                    << '\n';
          throw std::runtime_error("static frame skipped or reset");
        }
      } else {
        render(); // publish updated handle(s) outside the bounds-ready timer
        storage = tlasBytes(f);
      }
      std::cout << "scene=" << scene << " renderer=" << subtype
                << " phase=" << phase << " iteration=" << n << " ms=" << ms
                << " tlas_bytes=" << storage
                << " world_builds=" << timedBuilds.world
                << " surface_blas=" << timedBuilds.surface
                << " volume_blas=" << timedBuilds.volume
                << " proxy_blas=" << timedBuilds.proxy << '\n';
    }
  }
  auto pixels = channel<Vec4>(d, f, "channel.color", SIZE);
  for (const auto &p : pixels)
    for (auto v : p)
      require(std::isfinite(v), "nonfinite frame");
}
} // namespace

int main(int argc, char **argv)
try {
  const bool parity = argc == 2 && std::string(argv[1]) == "--parity";
  if (!parity && argc != 1) {
    std::cerr << "Usage: BenchmarkVolumeOverlap [--parity]\n";
    return 2;
  }
  if (!parity)
    require(optixInit() == OPTIX_SUCCESS, "OptiX initialization");
  auto d = makeVisRTXDevice(status);
  require(d != nullptr, "device creation");
  const ObjectOwner owner(d, d);
  anari::commitParameters(d, d);
  if (parity) {
    for (auto renderer :
        {"fast", "interactive", "quality", "debug", "isvol", "test"})
      for (auto scene : {"none", "single", "disjoint"})
        run(d, scene, renderer, true);
    return 0;
  }
  for (auto renderer : {"interactive", "quality"})
    for (auto scene : {"none", "disjoint", "nested", "heavy"})
      run(d, scene, renderer, false);
  return 0;
} catch (const std::exception &error) {
  std::cerr << "BenchmarkVolumeOverlap: " << error.what() << '\n';
  return 1;
}
