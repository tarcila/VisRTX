// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <dlfcn.h>
#include <optix_function_table.h>
#include <atomic>
#include <utility>
#include "VolumeOverlapFixture.h"

namespace {
using namespace visrtx::fogtest;
OptixQueryFunctionTable_t *driverQuery{};
OptixFunctionTable *dispatch{};
thread_local bool captureDriver{};
int errors{};

void status(const void *,
    ANARIDevice,
    ANARIObject,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *message)
{
  if (severity <= ANARI_SEVERITY_ERROR) {
    std::fprintf(stderr, "%s\n", message);
    if (!std::strstr(message, "OPTIX_ERROR_DEVICE_OUT_OF_MEMORY"))
      std::exit(1);
    ++errors;
  }
}

void complete(const void *user, ANARIDevice, ANARIFrame)
{
  ++*static_cast<std::atomic<int> *>(const_cast<void *>(user));
}

constexpr UVec2 size{5, 3}; // include incomplete 2x2 checkerboard blocks
void configure(anari::Device d,
    anari::Frame f,
    anari::Renderer r,
    anari::Camera c,
    anari::World w,
    std::atomic<int> &completions)
{
  anari::setParameter(d, f, "size", size);
  anari::setParameter(d, f, "renderer", r);
  anari::setParameter(d, f, "camera", c);
  anari::setParameter(d, f, "world", w);
  anari::setParameter(d, f, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, f, "channel.depth", ANARI_FLOAT32);
  for (auto name : {"channel.normal", "channel.albedo"})
    anari::setParameter(d, f, name, ANARI_FLOAT32_VEC3);
  for (auto name :
      {"channel.primitiveId", "channel.objectId", "channel.instanceId"})
    anari::setParameter(d, f, name, ANARI_UINT32);
  ANARIFrameCompletionCallback cb = complete;
  anari::setParameter(
      d, f, "frameCompletionCallback", ANARI_FRAME_COMPLETION_CALLBACK, &cb);
  anari::setParameter(d,
      f,
      "frameCompletionCallbackUserData",
      static_cast<void *>(&completions));
  anari::setParameter(d, f, "accumulationVersion", uint64_t(1));
  anari::commitParameters(d, f);
}

void render(anari::Device d, anari::Frame f)
{
  anari::render(d, f);
  anari::wait(d, f);
}
int samples(anari::Device d, anari::Frame f)
{
  int n = -1;
  anari::getProperty(d, f, "numSamples", n);
  return n;
}

bool run(anari::Device d, bool checkerboard)
{
  auto red = slab(d, {1, 0, 0}, .04f, 7);
  const ObjectOwner vo(d, red);
  auto i = place(d,
      {red, red, red, red, red, red, red, red, red, red, red, red},
      1,
      1,
      11);
  const ObjectOwner io(d, i);
  auto w = anari::newObject<anari::World>(d);
  const ObjectOwner wo(d, w);
  anari::setParameterArray1D(d, w, "instance", &i, 1);
  anari::commitParameters(d, w);
  auto c = anari::newObject<anari::Camera>(d, "orthographic");
  const ObjectOwner co(d, c);
  anari::setParameter(d, c, "position", Vec3{});
  anari::setParameter(d, c, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, c, "height", .1f);
  anari::commitParameters(d, c);
  auto r = anari::newObject<anari::Renderer>(d, "interactive");
  const ObjectOwner ro(d, r);
  anari::setParameter(d, r, "background", Vec4{});
  anari::setParameter(d, r, "denoise", false);
  anari::setParameter(d, r, "checkerboarding", checkerboard);
  anari::setParameter(
      d, r, "fireflyFilterMode", checkerboard ? "trim" : "clamp");
  anari::setParameter(d, r, "volumeSamplingRate", 2.f);
  anari::commitParameters(d, r);
  std::atomic<int> completed{0}, controlCompleted{0};
  auto f = anari::newObject<anari::Frame>(d);
  const ObjectOwner fo(d, f);
  auto control = anari::newObject<anari::Frame>(d);
  const ObjectOwner controlOwner(d, control);
  configure(d, f, r, c, w, completed);
  configure(d, control, r, c, w, controlCompleted);
  const int tiles = checkerboard ? 4 : 1;
  for (int n = 0; n < 2 * tiles + 1; ++n) {
    render(d, f);
    render(d, control);
  }
  bool ok = true;
  for (bool reset : {false, true}) {
    const auto before = readImage(d, f, size);
    float duration = -1.f;
    ok &= anari::getProperty(d, f, "duration", duration) && duration >= 0.f;
    const int n = samples(d, f), calls = completed, previousErrors = errors;
    for (auto &p : before.color)
      ok &= std::abs(p[3] - (1.f - std::pow(.96f, 12))) < .01f;
    if (reset) {
      transform(
          d, i, 0, 2, 1); // old depth must survive rejection, not recovery
      for (auto frame : {f, control}) {
        anari::setParameter(d, frame, "accumulationVersion", uint64_t(2));
        anari::commitParameters(d, frame);
      }
    }
    auto realLaunch = std::exchange(dispatch->optixLaunch,
        [](auto...) { return OPTIX_ERROR_DEVICE_OUT_OF_MEMORY; });
    render(d, f);
    dispatch->optixLaunch = realLaunch;
    const auto after = readImage(d, f, size);
    float afterDuration = -1.f;
    ok &= anari::getProperty(d, f, "duration", afterDuration)
        && afterDuration == duration;
    const bool unchanged = sameAuxiliary(before, after, "rejection")
        && before.color == after.color;
    std::fprintf(stderr,
        "checkerboard=%d reset=%d samples=%d->%d completions=%d->%d unchanged=%d\n",
        checkerboard,
        reset,
        n,
        samples(d, f),
        calls,
        int(completed),
        unchanged);
    ok &= errors == previousErrors + 1 && n > 0 && n == samples(d, f)
        && calls == completed && unchanged;
    // No recommit: compare every tile of the retry to the uninterrupted frame.
    for (int k = 0; k < tiles; ++k) {
      render(d, f);
      render(d, control);
      const auto retry = readImage(d, f, size),
                 reference = readImage(d, control, size);
      ok &= completed == calls + k + 1 && completed == controlCompleted
          && samples(d, f) == samples(d, control)
          && sameAuxiliary(retry, reference, "retry")
          && retry.color == reference.color;
      if (reset && k + 1 == tiles)
        ok &= retry.depth.front() > before.depth.front() + 0.5f;
    }
  }
  return ok;
}
} // namespace

// Linux OptiX stubs load their private function table via dlopen/dlsym. Capture
// that one query, not the CUDA driver or a production fault-injection hook.
extern "C" void *dlopen(const char *name, int flags) noexcept
{
  auto open = reinterpret_cast<decltype(&dlopen)>(dlsym(RTLD_NEXT, "dlopen"));
  void *handle = open(name, flags);
  if (captureDriver && handle && name
      && !std::strcmp(name, "libnvoptix.so.1")) {
    captureDriver = false;
    driverQuery = reinterpret_cast<OptixQueryFunctionTable_t *>(
        dlsym(handle, "optixQueryFunctionTable"));
    return open(nullptr, flags);
  }
  return handle;
}
extern "C" OptixResult optixQueryFunctionTable(int abi,
    unsigned count,
    OptixQueryFunctionTableOptions *keys,
    const void **values,
    void *table,
    size_t bytes)
{
  if (!driverQuery || abi != OPTIX_ABI_VERSION
      || bytes != sizeof(OptixFunctionTable))
    std::abort();
  dispatch = static_cast<OptixFunctionTable *>(table);
  return driverQuery(abi, count, keys, values, table, bytes);
}

int main()
{
  captureDriver = true;
  auto d = makeVisRTXDevice(status);
  const ObjectOwner deviceOwner(d, d);
  anari::commitParameters(d, d);
  // Device initialization is lazy; creating an object initializes OptiX.
  const ObjectOwner init(d, anari::newObject<anari::World>(d));
  if (!dispatch)
    return 1;
  const bool full = run(d, false);
  return run(d, true) && full ? 0 : 1;
}
