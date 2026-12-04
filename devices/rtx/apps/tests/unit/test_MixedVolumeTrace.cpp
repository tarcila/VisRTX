// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "MixedVolumeProbe_ptx.cu" // shared probe ABI, without device programs
#include "utility/DeviceBuffer.h"

#include <nanovdb/tools/CreateNanoGrid.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <nonstd/scope.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace visrtx;
using namespace probe;
using Slot = SbtCallableEntryPoints;
using Entry = SpatialFieldSamplerEntryPoints;

void check(OptixResult status)
{
  if (status != OPTIX_SUCCESS)
    throw std::runtime_error(optixGetErrorName(status));
}
void check(cudaError_t status)
{
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool ok, const char *what)
{
  if (!ok)
    throw std::runtime_error(what);
}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record
{
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// Own input, SBT and AS buffers for the full fixture lifetime. DeviceBuffer
// handles allocation and retirement; check each transfer here as test evidence.
struct Storage
{
  CUdeviceptr allocate(size_t bytes);
  template <typename T>
  CUdeviceptr upload(const T *data, size_t count = 1);
  std::deque<DeviceBuffer> buffers;
};
CUdeviceptr Storage::allocate(size_t bytes)
{
  auto &buf = buffers.emplace_back();
  check(buf.tryReserve(bytes));
  return reinterpret_cast<CUdeviceptr>(buf.ptr());
}
template <typename T>
CUdeviceptr Storage::upload(const T *data, size_t count)
{
  auto ptr = allocate(sizeof(T) * count);
  check(cudaMemcpy(reinterpret_cast<void *>(ptr),
      data,
      sizeof(T) * count,
      cudaMemcpyHostToDevice));
  return ptr;
}

struct Texture
{
  Texture(const cudaChannelFormatDesc &format,
      cudaExtent extent,
      const void *src,
      size_t rowBytes,
      bool normalized);
  ~Texture();
  Texture(const Texture &) = delete;
  Texture &operator=(const Texture &) = delete;
  cudaArray_t array{};
  cudaTextureObject_t object{};
};
Texture::Texture(const cudaChannelFormatDesc &format,
    cudaExtent extent,
    const void *src,
    size_t rowBytes,
    bool normalized)
{
  check(cudaMalloc3DArray(&array, &format, extent));
  auto rollback = nonstd::make_scope_exit([&] { cudaFreeArray(array); });
  cudaMemcpy3DParms copy{};
  extent.height = std::max(size_t(1), extent.height);
  extent.depth = std::max(size_t(1), extent.depth);
  copy.extent = extent;
  copy.kind = cudaMemcpyHostToDevice;
  copy.dstArray = array;
  copy.srcPtr = make_cudaPitchedPtr(
      const_cast<void *>(src), rowBytes, extent.width, extent.height);
  check(cudaMemcpy3D(&copy));
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = array;
  cudaTextureDesc desc{};
  desc.normalizedCoords = normalized;
  std::fill_n(desc.addressMode, 3, cudaAddressModeClamp);
  desc.filterMode = cudaFilterModePoint;
  desc.readMode = cudaReadModeElementType;
  check(cudaCreateTextureObject(&object, &res, &desc, nullptr));
  rollback.release();
}
Texture::~Texture()
{
  cudaDestroyTextureObject(object);
  cudaFreeArray(array);
}

OptixTraversableHandle build(
    OptixDeviceContext ctx, Storage &store, const OptixBuildInput &input)
{
  OptixAccelBuildOptions opts{};
  opts.operation = OPTIX_BUILD_OPERATION_BUILD;
  OptixAccelBufferSizes sizes{};
  check(optixAccelComputeMemoryUsage(ctx, &opts, &input, 1, &sizes));
  OptixTraversableHandle handle{};
  check(optixAccelBuild(ctx,
      nullptr,
      &opts,
      &input,
      1,
      store.allocate(sizes.tempSizeInBytes),
      sizes.tempSizeInBytes,
      store.allocate(sizes.outputSizeInBytes),
      sizes.outputSizeInBytes,
      &handle,
      nullptr,
      0));
  return handle;
}

std::array<OptixTraversableHandle, 2> makeWorlds(
    OptixDeviceContext ctx, Storage &store)
{
  unsigned flags = OPTIX_GEOMETRY_FLAG_NONE;
  const float3 vertices[] = {{0, 0, 2}, {2, 0, 2}, {0, 2, 2}};
  const auto vertexBuf = store.upload(vertices, 3);
  OptixBuildInput tri{};
  tri.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
  tri.triangleArray.vertexBuffers = &vertexBuf;
  tri.triangleArray.numVertices = 3;
  tri.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
  tri.triangleArray.flags = &flags;
  tri.triangleArray.numSbtRecords = 1;
  const auto surface = build(ctx, store, tri);

  const OptixAabb bounds{0, 0, 0, 1, 1, 1};
  const auto bbox = store.upload(&bounds);
  OptixBuildInput box{};
  box.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
  box.customPrimitiveArray.aabbBuffers = &bbox;
  box.customPrimitiveArray.numPrimitives = 1;
  box.customPrimitiveArray.numSbtRecords = 1;
  box.customPrimitiveArray.flags = &flags;
  const auto volume = build(ctx, store, box);

  std::array<OptixInstance, 3> instances{};
  for (int i = 0; i < 3; ++i) {
    auto &inst = instances[i];
    inst.transform[0] = inst.transform[5] = 1;
    inst.transform[10] = i == 1 ? 1 : 4;
    inst.transform[11] = i == 1 ? 0 : (i == 0 ? 1 : 1.5f);
    inst.instanceId = 11 + i;
    inst.visibilityMask = 1u << i;
    inst.sbtOffset = i == 1 ? SBT_TRIANGLE_OFFSET : SBT_VOLUME_OFFSET;
    inst.traversableHandle = i == 1 ? surface : volume;
  }
  std::array<OptixTraversableHandle, 2> worlds;
  for (auto &world : worlds) {
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        store.upload(instances.data(), instances.size());
    input.instanceArray.numInstances = instances.size();
    world = build(ctx, store, input);
    std::reverse(instances.begin(), instances.end());
  }
  return worlds;
}

struct Programs
{
  OptixDeviceContext ctx;
  OptixPipelineCompileOptions options{};
  std::vector<OptixProgramGroup> groups;
  OptixModule load(const char *path);
  OptixProgramGroup group(const OptixProgramGroupDesc &desc);
};
OptixModule Programs::load(const char *path)
{
  std::ifstream file(path, std::ios::binary);
  require(file.good(), path);
  std::string ptx{std::istreambuf_iterator<char>(file), {}};
  OptixModuleCompileOptions opts{};
  OptixModule module{};
  check(optixModuleCreate(
      ctx, &opts, &options, ptx.data(), ptx.size(), nullptr, nullptr, &module));
  return module;
}
OptixProgramGroup Programs::group(const OptixProgramGroupDesc &desc)
{
  OptixProgramGroup pg{};
  OptixProgramGroupOptions opts{};
  check(optixProgramGroupCreate(ctx, &desc, 1, &opts, nullptr, nullptr, &pg));
  groups.push_back(pg);
  return pg;
}
Record record(OptixProgramGroup pg)
{
  Record rec{};
  check(optixSbtRecordPackHeader(pg, &rec));
  return rec;
}

struct Family
{
  Slot slot;
  const char *name;
  const char *path;
};
constexpr Family families[] = {{Slot::SpatialFieldSamplerRegular,
                                   "StructuredRegular",
                                   StructuredRegularSampler_PATH},
    {Slot::SpatialFieldSamplerRectilinear,
        "StructuredRectilinear",
        StructuredRectilinearSampler_PATH},
    {Slot::SpatialFieldSamplerNvdbFloat, "NvdbFloat", NvdbRegularSampler_PATH},
    {Slot::SpatialFieldSamplerNvdbRectilinearFloat,
        "NvdbRectilinearFloat",
        NvdbRectilinearSampler_PATH},
    {Slot::SpatialFieldSamplerCustom, "Custom", CustomFieldSampler_PATH}};

OptixPipeline makePipeline(OptixDeviceContext ctx,
    Storage &store,
    OptixShaderBindingTable &sbt,
    bool intervals)
{
  Programs p{ctx};
  p.options.traversableGraphFlags =
      OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
  p.options.numPayloadValues = 5; // production Quality query
  p.options.numAttributeValues = 8; // albedo, extinction, stream tag, normal
  p.options.usesPrimitiveTypeFlags =
      OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
  p.options.pipelineLaunchParamsVariableName = "probeParams";
  auto mod = p.load(MixedVolumeProbe_PATH);
  OptixProgramGroupDesc pg{};
  pg.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  pg.raygen = {mod, intervals ? "__raygen__intervalProbe" : "__raygen__probe"};
  auto rg = record(p.group(pg));
  sbt.raygenRecord = store.upload(&rg);
  pg = {};
  pg.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  pg.miss = {mod, "__miss__probe"};
  auto ms = record(p.group(pg));
  std::vector<Record> misses(SBT_VOLUME_INTERVAL_RAY + 1, ms);
  sbt.missRecordBase = store.upload(misses.data(), misses.size());
  sbt.missRecordCount = misses.size();
  sbt.missRecordStrideInBytes = sizeof(Record);
  pg = {};
  pg.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  pg.hitgroup.moduleCH = pg.hitgroup.moduleAH = mod;
  pg.hitgroup.entryFunctionNameCH = "__closesthit__surface";
  pg.hitgroup.entryFunctionNameAH = "__anyhit__surface";
  auto surface = record(p.group(pg));
  pg.hitgroup.moduleAH = nullptr;
  pg.hitgroup.entryFunctionNameAH = nullptr;
  pg.hitgroup.entryFunctionNameCH = "__closesthit__volume";
  pg.hitgroup.moduleIS = mod;
  pg.hitgroup.entryFunctionNameIS = "__intersection__probe";
  auto volume = record(p.group(pg));
  std::vector<Record> hits(2 * NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES, surface);
  hits[NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES + SBT_VOLUME_OFFSET] = volume;
  // Row zero actually runs the shipped intersection and closest-hit programs.
  pg.hitgroup.moduleCH = p.load(Quality_PATH);
  pg.hitgroup.entryFunctionNameCH = "__closesthit__qualityVolume";
  pg.hitgroup.moduleIS = p.load(Intersectors_PATH);
  pg.hitgroup.entryFunctionNameIS = "__intersection__qualityVolume";
  hits[SBT_VOLUME_OFFSET] = record(p.group(pg));
  if (intervals) {
    pg.hitgroup.moduleCH = nullptr;
    pg.hitgroup.entryFunctionNameCH = nullptr;
    pg.hitgroup.entryFunctionNameIS = "__intersection__volume";
    pg.hitgroup.moduleAH = pg.hitgroup.moduleIS;
    pg.hitgroup.entryFunctionNameAH = "__anyhit__volumeInterval";
    hits.resize(
        hitgroupSbtRowOffset(SBT_VOLUME_INTERVAL_RAY) + SBT_VOLUME_OFFSET + 1,
        record(p.group(pg)));
  }
  sbt.hitgroupRecordBase = store.upload(hits.data(), hits.size());
  sbt.hitgroupRecordStrideInBytes = sizeof(Record);
  sbt.hitgroupRecordCount = hits.size();

  std::vector<Record> callables(size_t(Slot::Last));
  for (const auto &family : families) {
    const auto field = p.load(family.path);
    auto callable = [&](Entry entry, std::string name) {
      OptixProgramGroupDesc dc{};
      dc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
      dc.callables.moduleDC = field;
      dc.callables.entryFunctionNameDC = name.c_str();
      auto rec = record(p.group(dc));
      if (family.slot == families[0].slot)
        std::fill(callables.begin(), callables.end(), rec);
      callables[size_t(family.slot) + size_t(entry)] = rec;
    };
    callable(Entry::SampleDistance,
        std::string("__direct_callable__sampleDistance") + family.name);
    if (family.slot == Slot::SpatialFieldSamplerCustom) {
      callable(Entry::Init, "__direct_callable__initCustomSampler");
      callable(Entry::SampleValue, "__direct_callable__sampleValueCustom");
      callable(Entry::SampleNormal, "__direct_callable__sampleNormalCustom");
    }
  }
  sbt.callablesRecordBase = store.upload(callables.data(), callables.size());
  sbt.callablesRecordStrideInBytes = sizeof(Record);
  sbt.callablesRecordCount = callables.size();
  OptixPipeline pipe{};
  OptixPipelineLinkOptions link{};
  link.maxTraceDepth = 1;
  check(optixPipelineCreate(ctx,
      &p.options,
      &link,
      p.groups.data(),
      p.groups.size(),
      nullptr,
      nullptr,
      &pipe));
  OptixStackSizes stack{};
  for (auto group : p.groups)
    check(optixUtilAccumulateStackSizes(group, &stack, pipe));
  unsigned traversal, state, continuation;
  check(optixUtilComputeStackSizes(
      &stack, 1, 0, 2, &traversal, &state, &continuation));
  check(optixPipelineSetStackSize(pipe, traversal, state, continuation, 2));
  std::cout << "stack traversal/state/continuation=" << traversal << '/'
            << state << '/' << continuation << '\n';
  return pipe;
}

bool same(const Result &a, const Result &b)
{
  return a.kind == b.kind && a.t == b.t && a.occurrence == b.occurrence
      && a.color == b.color && a.extinction == b.extinction
      && a.streamTag == b.streamTag && a.normal == b.normal
      && a.binding == b.binding;
}
void expect(const Result &r, const Result &want, const char *name)
{
  if (!same(r, want)) {
    auto print = [](const Result &v) {
      std::cerr << "kind=" << v.kind << " t=" << v.t
                << " occurrence=" << v.occurrence << " color=" << v.color.x
                << ',' << v.color.y << ',' << v.color.z
                << " extinction=" << v.extinction << " tag=" << v.streamTag
                << " normal=" << v.normal.x << ',' << v.normal.y << ','
                << v.normal.z;
    };
    std::cerr << name << ": expected ";
    print(want);
    std::cerr << "; got ";
    print(r);
    std::cerr << '\n';
    throw std::runtime_error(name);
  }
}

struct Slab
{
  VolumeOccurrenceKey key;
  float lo, hi;
};

// Independent oracle: union each key's supports, then sweep those unions.
std::vector<SegmentMember> reference(
    std::vector<Slab> reports, float origin, float lower, float upper)
{
  std::sort(reports.begin(), reports.end(), [](const Slab &a, const Slab &b) {
    return a.key < b.key || (!(b.key < a.key) && a.lo < b.lo);
  });
  std::vector<Slab> unions;
  std::vector<float> boundaries;
  for (auto s : reports) {
    s.lo = std::max(s.lo - origin, lower);
    s.hi = std::min(s.hi - origin, upper);
    if (!(s.lo < s.hi))
      continue;
    if (!unions.empty() && !(unions.back().key < s.key)
        && s.lo <= unions.back().hi)
      unions.back().hi = std::max(unions.back().hi, s.hi);
    else
      unions.push_back(s);
  }
  for (auto s : unions) {
    boundaries.push_back(s.lo);
    boundaries.push_back(s.hi);
  }
  std::sort(boundaries.begin(), boundaries.end());
  std::vector<SegmentMember> expected;
  for (size_t i = 1; i < boundaries.size(); ++i) {
    float lo = boundaries[i - 1], hi = boundaries[i];
    if (lo == hi)
      continue;
    for (unsigned replay : {0u, 1u}) {
      for (auto s : unions) {
        if (s.lo > lo || lo >= s.hi)
          continue;
        bool mixed = std::any_of(unions.begin(), unions.end(), [&](Slab other) {
          return (s.key < other.key || other.key < s.key) && s.lo < other.hi
              && other.lo < s.hi;
        });
        expected.push_back({s.key, lo, hi, mixed, replay});
      }
    }
  }
  return expected;
}

void runIntervals(OptixDeviceContext ctx,
    Storage &store,
    OptixPipeline pipeline,
    const OptixShaderBindingTable &sbt)
{
  // Several constituent reports deliberately alias one logical occurrence.
  // Same transform throughout: local z = (world z - 1)/2.
  const std::vector<Slab> slabs = {{{3, 7}, 1, 4},
      {{3, 7}, 2, 5},
      {{3, 7}, 1, 4},
      {{3, 9}, 2, 3},
      {{1, 7}, 2, 3},
      {{4, 0}, 4, 6},
      {{3, 7}, 7, 8},
      {{3, 7}, 7.5f, 8.5f},
      {{5, 7}, 8.5f, 9},
      {{5, 7}, std::nextafter(9.f, 10.f), 10}};
  std::vector<InstanceVolumeGPUData> placements;
  std::vector<VolumeGPUData> volumes;
  std::vector<OptixInstance> instances;
  unsigned flags = OPTIX_GEOMETRY_FLAG_NONE;
  for (auto s : slabs) {
    const float lo = (s.lo - 1) * .5f, hi = (s.hi - 1) * .5f;
    const OptixAabb aabb{0, 0, lo, 1, 1, hi};
    auto addr = store.upload(&aabb);
    OptixBuildInput box{};
    box.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    box.customPrimitiveArray.aabbBuffers = &addr;
    box.customPrimitiveArray.numPrimitives = 1;
    box.customPrimitiveArray.numSbtRecords = 1;
    box.customPrimitiveArray.flags = &flags;
    OptixInstance inst{};
    inst.instanceId = placements.size();
    inst.sbtOffset = SBT_VOLUME_OFFSET;
    inst.visibilityMask = VISRTX_MASK_VOLUME;
    inst.transform[0] = inst.transform[5] = inst.transform[11] = 1;
    inst.transform[10] = 2;
    inst.traversableHandle = build(ctx, store, box);
    instances.push_back(inst);
    VolumeBindingGPUData binding{int(volumes.size()), s.key.binding};
    auto &v = volumes.emplace_back();
    v.bounds = {{0, 0, lo}, {1, 1, hi}};
    auto &iv = placements.emplace_back();
    iv.placement = s.key.placement;
    iv.bindings =
        reinterpret_cast<VolumeBindingGPUData *>(store.upload(&binding));
  }
  FrameGPUData frame{};
  SpatialFieldGPUData field{};
  field.roi = {vec3(-100), vec3(100)};
  frame.registry.fields =
      reinterpret_cast<SpatialFieldGPUData *>(store.upload(&field));
  frame.registry.volumes = reinterpret_cast<VolumeGPUData *>(
      store.upload(volumes.data(), volumes.size()));
  frame.world.volumeInstances = reinterpret_cast<InstanceVolumeGPUData *>(
      store.upload(placements.data(), placements.size()));
  frame.world.numVolumeInstances = placements.size();
  Params p{};
  p.intervals = reinterpret_cast<IntervalOutput *>(
      store.allocate(sizeof(IntervalOutput)));
  for (int order = 0; order != 2; ++order) {
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        store.upload(instances.data(), instances.size());
    input.instanceArray.numInstances = instances.size();
    frame.world.worldTraversable = build(ctx, store, input);
    p.frame = reinterpret_cast<FrameGPUData *>(store.upload(&frame));
    for (auto origin : {0.f, 1.f, 2.5f, 9.f}) {
      for (auto range : {std::array<float, 2>{0, 10},
               {1.25f, 4.25f},
               {0, 2},
               {0, 1},
               {2, 2}}) {
        auto wanted = reference(slabs, origin, range[0], range[1]);
        for (bool tiny : {false, true}) {
          p.originZ = origin;
          p.lower = range[0];
          p.limit = range[1];
          p.tiny = tiny;
          check(optixLaunch(
              pipeline, nullptr, store.upload(&p), sizeof(p), &sbt, 1, 1, 1));
          IntervalOutput out;
          check(cudaMemcpy(
              &out, p.intervals, sizeof(out), cudaMemcpyDeviceToHost));
          if (out.count != wanted.size())
            std::cerr << "interval members: wanted " << wanted.size()
                      << ", got " << out.count << '\n';
          require(
              out.count == wanted.size(), "incomplete or duplicate support");
          require(!out.invalidHit, "invalid local hit or changed shading RNG");
          for (size_t i = 0; i < wanted.size(); ++i) {
            auto a = out.members[i], b = wanted[i];
            require(!(a.key < b.key || b.key < a.key) && a.lo == b.lo
                    && a.hi == b.hi && a.mixed == b.mixed
                    && a.replay == b.replay,
                "segment or active-set mismatch");
          }
        }
      }
    }
    std::reverse(instances.begin(), instances.end());
  }
}

void run(bool intervals)
{
  check(cudaFree(nullptr));
  check(optixInit());
  OptixDeviceContextOptions options{};
  options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
  options.logCallbackLevel = 4;
  options.logCallbackFunction =
      [](unsigned level, const char *tag, const char *msg, void *) {
        std::cerr << "OptiX[" << level << "][" << tag << "] " << msg << '\n';
      };
  OptixDeviceContext ctx{};
  check(optixDeviceContextCreate(nullptr, &options, &ctx));
  // Destroying the context also releases the pipeline, modules and groups.
  auto cleanup =
      nonstd::make_scope_exit([&] { optixDeviceContextDestroy(ctx); });
  Storage storage;
  OptixShaderBindingTable sbt{};
  auto pipeline = makePipeline(ctx, storage, sbt, intervals);
  if (intervals) {
    runIntervals(ctx, storage, pipeline, sbt);
    return;
  }
  auto worlds = makeWorlds(ctx, storage);
  DeviceBuffer args;
  check(args.tryReserve(sizeof(Params)));
  Params p{};
  p.result = reinterpret_cast<Result *>(storage.allocate(sizeof(Result)));
  auto trace = [&](float limit, unsigned mask) {
    p.limit = limit;
    p.mask = mask;
    check(cudaMemcpy(args.ptr(), &p, sizeof(p), cudaMemcpyHostToDevice));
    check(optixLaunch(pipeline,
        nullptr,
        reinterpret_cast<CUdeviceptr>(args.ptr()),
        sizeof(p),
        &sbt,
        1,
        1,
        1));
    Result r;
    check(cudaMemcpy(&r, p.result, sizeof(r), cudaMemcpyDeviceToHost));
    return r;
  };

  // Force a collision at local z=.5. The first volume spans world [1,5],
  // the second [1.5,5.5]. The surface at z=2 lies inside both intervals.
  p.analytic = 1;
  const Result event{Volume, 3, 11, {11, 0, 0}, 1, 11, vec3(0)};
  for (auto world : worlds) {
    p.world = world;
    p.originZ = 0;
    p.rejectSurface = 0;
    expect(trace(4, 5), event, "trace(4)");
    expect(trace(3.5f, 1), event, "trace(3.5)");
    expect(trace(2.5f, 5), {}, "suppressed");
    expect(trace(4, 7), {Surface, 2, 12}, "accepted surface");
    p.rejectSurface = 1;
    expect(trace(4, 7), event, "rejected surface");
    p.originZ = 2.25f;
    expect(trace(4, 7),
        {Volume, .75f, 11, {11, 0, 0}, 1, 11, vec3(0)},
        "start inside");
  }

  // Two TF bins with equal extinction but different colors make the result
  // depend on the sampled field value, not merely reaching the callable.
  float voxels[8];
  for (unsigned i = 0; i < 8; ++i)
    voxels[i] = i % 2 ? .875f : .625f;
  const float axis[] = {0, 1};
  const float4 colors[] = {{.125f, .25f, .5f, .75f}, {.875f, .5f, .25f, .75f}};
  Texture data(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      voxels,
      2 * sizeof(float),
      false);
  Texture lut(
      cudaCreateChannelDesc<float>(), {2, 0, 0}, axis, sizeof(axis), true);
  Texture tf(
      cudaCreateChannelDesc<float4>(), {2, 0, 0}, colors, sizeof(colors), true);
  nanovdb::tools::build::FloatGrid source(.75f);
  auto acc = source.getAccessor();
  for (int i = 0; i < 8; ++i)
    acc.setValue({i & 1, (i >> 1) & 1, i >> 2}, voxels[i]);
  auto handle = nanovdb::tools::createNanoGrid(source);
  auto grid = reinterpret_cast<void *>(storage.upload(
      static_cast<const char *>(handle.data()), handle.bufferSize()));

  // Lower bound zero exercises the residual free-flight and acceptance draws.
  const float2 bounds{0.f, .75f};
  VolumeGPUData vol{};
  vol.bounds = {vec3(0), vec3(1)};
  vol.data.tf1d.opacityBounds =
      reinterpret_cast<float2 *>(storage.upload(&bounds));
  vol.data.tf1d.tfTex = tf.object;
  vol.data.tf1d.valueRange = {0, 1};
  vol.data.tf1d.oneOverUnitDistance = 4.f;
  p.volume = reinterpret_cast<VolumeGPUData *>(storage.upload(&vol));
  p.originZ = 0;
  p.analytic = 0;
  p.rejectSurface = 0;
  for (const auto &family : families) {
    SpatialFieldGPUData f{};
    f.samplerCallableIndex = family.slot;
    f.grid.dims = ivec3(1);
    f.roi = f.grid.objectBounds = {vec3(0), vec3(1)};
    if (family.slot == Slot::SpatialFieldSamplerRegular) {
      auto &d = f.data.structuredRegular;
      d = {};
      d.texObj = data.object;
      d.invSpacing = vec3(1);
      d.dims = ivec3(2);
    } else if (family.slot == Slot::SpatialFieldSamplerRectilinear) {
      auto &d = f.data.structuredRectilinear;
      d = {};
      d.texObj = data.object;
      d.dims = ivec3(2);
      d.axisBoundsMax = vec3(1);
      std::fill_n(d.axisLUT, 3, lut.object);
    } else if (family.slot == Slot::SpatialFieldSamplerNvdbFloat) {
      f.data.nvdbRegular = {};
      f.data.nvdbRegular.gridData = grid;
      f.data.nvdbRegular.invTwoVoxelSize = vec3(.5f);
    } else if (family.slot == Slot::SpatialFieldSamplerNvdbRectilinearFloat) {
      auto &d = f.data.nvdbRectilinear;
      d = {};
      d.gridData = grid;
      d.invAvgVoxelSize = vec3(1.f);
      std::fill_n(d.axisLUT, 3, lut.object);
    } else {
      f.data.custom = {};
      f.data.custom.subType =
          ~0u; // no user sampler: production fallback value 0
    }
    FrameGPUData frame{};
    frame.registry.fields =
        reinterpret_cast<SpatialFieldGPUData *>(storage.upload(&f));
    p.frame = reinterpret_cast<FrameGPUData *>(storage.upload(&frame));
    // Seed 19 puts the first real collision in the later-entered volume.
    // Seed 14892 puts both sampled collisions behind the surface at t=2.
    constexpr unsigned surfaceFirstSeed = 14892u;
    for (unsigned seed : {1u, 19u, 113u, surfaceFirstSeed}) {
      p.seed = seed;
      p.world = worlds[0];
      auto a = trace(5, 1);
      auto b = trace(5, 4);
      for (auto r : {a, b}) {
        require(r.kind == Volume && r.t > 1 && r.t < 5,
            "expected sampled collision");
        const bool custom = family.slot == Slot::SpatialFieldSamplerCustom;
        require(r.color
                == (custom ? vec3(.125f, .25f, .5f) : vec3(.875f, .5f, .25f)),
            "sampled field/TF mismatch");
        require(
            glm::length(r.normal - (custom ? vec3(0) : vec3(-1, 0, 0))) < 1e-5f,
            "sampled field normal mismatch");
        require(std::abs(r.extinction - (-4.f * std::log(.25f))) < 1e-4f,
            "extinction mismatch");
      }
      require(a.occurrence == 11 && b.occurrence == 13 && a.t != b.t,
          "distinct occurrences");
      const Result winner = a.t < b.t ? a : b;
      require(winner.occurrence == (seed == 19 ? 13u : 11u),
          "seed did not select expected occurrence");
      const Result surface{Surface, 2, 12};
      const bool surfaceFirst = seed == surfaceFirstSeed;
      require(surfaceFirst ? surface.t < winner.t : winner.t < surface.t,
          "seed did not select expected surface/volume ordering");
      for (auto w : worlds) {
        p.world = w;
        expect(trace(5, 7),
            surfaceFirst ? surface : winner,
            surfaceFirst ? "nearer accepted surface" : "nearer sampled volume");
        // Isolate the volumes when replaying or suppressing the sampled hit.
        expect(trace(5, 5), winner, "sampled winner");
        expect(trace(std::nextafter(winner.t, 5.f), 5),
            winner,
            "sampled prefix replay");
        expect(trace(std::nextafter(winner.t, 0.f), 5),
            {},
            "sampled prefix suppression");
      }
    }
    // Inspect the real Quality payload with transformed, partly overlapping
    // occurrences. Use unrelated placement/binding and identical public IDs.
    const VolumeBindingGPUData bindings[] = {{0, 37}, {0, 41}};
    auto binding =
        reinterpret_cast<VolumeBindingGPUData *>(storage.upload(bindings, 2));
    std::array<InstanceVolumeGPUData, 14> placements{};
    for (unsigned i : {11u, 13u}) {
      placements[i].placement = i + 10;
      placements[i].id = 101;
      placements[i].bindings = binding + (i == 13);
      placements[i].worldToObject = mat3x4(1.f);
      placements[i].worldToObject[2][2] = .25f;
    }
    frame.registry.volumes = p.volume;
    frame.world.volumeInstances = reinterpret_cast<InstanceVolumeGPUData *>(
        storage.upload(placements.data(), placements.size()));
    p.quality = true;
    for (unsigned segment : {0u, 1u}) {
      p.segment = segment;
      p.seed = 72;
      p.originZ = segment ? 2.25f : 0.f;
      Result firstOrder;
      for (auto w : worlds) {
        frame.world.worldTraversable = w;
        p.frame = reinterpret_cast<FrameGPUData *>(storage.upload(&frame));
        auto a = trace(5, 1), b = trace(5, 4);
        require(a.kind == Volume && b.kind == Volume && a.t != b.t
                && a.occurrence == 21 && a.binding == 37 && b.occurrence == 23
                && b.binding == 41,
            "production Quality occurrence");
        const auto wanted = a.t < b.t ? a : b;
        const bool custom = family.slot == Slot::SpatialFieldSamplerCustom;
        require(wanted.streamTag == 0
                && wanted.color
                    == (custom ? vec3(.125f, .25f, .5f)
                               : vec3(.875f, .5f, .25f))
                && std::abs(wanted.extinction + 4.f * std::log(.25f)) < 1e-4f
                && glm::length(wanted.normal
                       - (custom || segment ? vec3(0) : vec3(-1, 0, 0)))
                    < 1e-5f,
            "production Quality attributes or shading RNG");
        if (w == worlds[0])
          firstOrder = wanted;
        expect(trace(5, 5),
            firstOrder,
            "production winner across traversal orders");
        expect(trace(std::nextafter(wanted.t, 5.f), 5),
            wanted,
            "production prefix");
        expect(trace(std::nextafter(wanted.t, 0.f), 5),
            {},
            "production suppression");
        ++p.seed;
        const auto nextSample = trace(5, 5);
        --p.seed;
        require(nextSample.kind == Volume && nextSample.t != wanted.t,
            "successive pixel samples must use different occurrence streams");
      }
    }
    // The TF is constant in opacity. With the exact lower bound every real
    // collision is a control flight; loosening only the upper bound can add
    // residual nulls, but must not move that flight or its prefix.
    p.originZ = 0;
    p.segment = 0;
    p.seed = 72;
    auto setBounds = [&](float2 b) {
      check(cudaMemcpy(vol.data.tf1d.opacityBounds, &b, sizeof(b),
          cudaMemcpyHostToDevice));
    };
    setBounds({.75f, .75f});
    const auto control = trace(5, 1);
    require(control.kind == Volume, "expected a control collision");
    setBounds({.75f, .9999f});
    expect(trace(5, 1), control, "residual nulls must not move control");
    expect(trace(std::nextafter(control.t, 5.f), 1), control, "control prefix");
    expect(trace(std::nextafter(control.t, 0.f), 1), {}, "control suppression");
    setBounds(bounds);
    p.quality = false;
    p.originZ = 0;
    std::cout << family.name
              << ": prefix, suppression, order, attributes passed\n";
  }
}
} // namespace

int main(int argc, char **argv)
{
  try {
    run(argc == 2 && std::string(argv[1]) == "--intervals");
  } catch (const std::exception &e) {
    std::cerr << "MixedVolumeTrace: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
