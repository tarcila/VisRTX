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
#include <cstring>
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

enum class ProbeMode
{
  Mixed,
  Intervals,
  Appearance,
  Secondary
};

OptixPipeline makePipeline(OptixDeviceContext ctx,
    Storage &store,
    OptixShaderBindingTable &sbt,
    ProbeMode mode)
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
  pg.raygen = {mod,
      mode == ProbeMode::Secondary        ? "__raygen__secondaryProbe"
          : mode == ProbeMode::Appearance ? "__raygen__appearanceProbe"
          : mode == ProbeMode::Intervals  ? "__raygen__intervalProbe"
                                          : "__raygen__probe"};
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
  if (mode == ProbeMode::Appearance) {
    pg.hitgroup.moduleCH = mod;
    pg.hitgroup.entryFunctionNameCH = "__closesthit__legacyVolume";
    pg.hitgroup.entryFunctionNameIS = "__intersection__volume";
    hits[SBT_VOLUME_OFFSET] = record(p.group(pg));
  }
  if (mode == ProbeMode::Secondary) {
    auto blocker = pg;
    blocker.hitgroup.moduleCH = nullptr;
    blocker.hitgroup.entryFunctionNameCH = nullptr;
    blocker.hitgroup.moduleAH = mod;
    blocker.hitgroup.moduleIS = nullptr;
    blocker.hitgroup.entryFunctionNameIS = nullptr;
    blocker.hitgroup.entryFunctionNameAH = "__anyhit__probeBlocker";
    hits[NUM_SBT_PRIMITIVE_INTERSECTOR_ENTRIES + SBT_TRIANGLE_OFFSET] =
        record(p.group(blocker));
  }
  if (mode != ProbeMode::Mixed) {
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
      if (family.slot == families[0].slot && entry == Entry::SampleDistance)
        std::fill(callables.begin(), callables.end(), rec);
      callables[size_t(family.slot) + size_t(entry)] = rec;
    };
    callable(Entry::SampleDistance,
        std::string("__direct_callable__sampleDistance") + family.name);
    if (mode == ProbeMode::Secondary)
      callable(Entry::RatioTrackTransmittance,
          std::string("__direct_callable__ratioTrackTransmittance")
              + family.name);
    if (mode == ProbeMode::Appearance)
      callable(Entry::AppearanceSample,
          std::string("__direct_callable__appearanceSample") + family.name);
    if (mode == ProbeMode::Appearance || mode == ProbeMode::Secondary)
      callable(Entry::RayMarchVolume,
          std::string("__direct_callable__rayMarchVolume") + family.name);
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

// One transformed unit cube per occurrence. Public IDs deliberately run
// opposite to placement keys so an ID-based tie break fails.
struct Medium
{
  float lo, hi, alpha, step;
  unsigned key;
  bool blue{};
  int field{}; // x gradient, NaN, edge of hole, y gradient or z step
  float unitDistance{1.f};
  unsigned binding{};
  float supportLo{}, supportHi{1.f};
  bool rotate{}, physical{};
};

template <typename Scene>
void runSecondary(Storage &store,
    OptixPipeline pipeline,
    const OptixShaderBindingTable &sbt,
    Params &p,
    Scene scene)
{
  constexpr unsigned n = 100000;
  std::vector<SecondaryOutput> readings(n);
  p.secondary = reinterpret_cast<SecondaryOutput *>(
      store.allocate(n * sizeof(SecondaryOutput)));
  auto trace = [&](unsigned samples) {
    check(optixLaunch(
        pipeline, nullptr, store.upload(&p), sizeof(p), &sbt, samples, 1, 1));
    check(cudaMemcpy(readings.data(),
        p.secondary,
        samples * sizeof(SecondaryOutput),
        cudaMemcpyDeviceToHost));
    glm::dvec3 sum(0);
    for (unsigned i = 0; i < samples; ++i)
      sum += glm::dvec3(readings[i].factor);
    return vec3(sum / double(samples));
  };
  scene({});
  p.ao = true;
  const auto ao = trace(1);
  require(ao.x > 0.f && ao.x < 1.f, "AO control must see a partial blocker");
  // Same placement/binding: [1,1.5] U [1.375,1.625] U [1.75,2].
  // The second binding and a transformed copy count independently.
  Medium a{1, 2, .5f, 1.f / 512, 7};
  auto b = a, c = a, slot = a, nested = a;
  a.supportHi = .5f;
  b.supportLo = .375f;
  b.supportHi = .625f;
  c.supportLo = .75f;
  slot.binding = 1;
  slot.supportLo = .25f;
  slot.supportHi = .75f;
  nested.key = 8;
  nested.lo = 1.25f;
  nested.hi = 1.75f;
  auto shorter = a;
  shorter.supportHi = .125f; // same start as a, different exit
  bool ok = true;
  for (bool overflow : {false, true}) {
    std::vector<Medium> pieces{a, b, c, slot, nested, shorter};
    if (overflow)
      pieces.insert(pieces.end(), 8, a);
    for (bool reverse : {false, true}) {
      if (reverse)
        std::reverse(pieces.begin(), pieces.end());
      scene(pieces);
      p.ao = true;
      p.opaque = false;
      require(trace(1) == ao, "volumes or proxy changed isolated AO factor");
      p.ao = false;
      for (bool opaque : {false, true}) {
        p.opaque = opaque;
        for (float end : {1.5f, 3.f}) {
          const bool inside = end < 2.f;
          p.limit = end;
          const float volumeT = std::pow(.5f, inside ? 1.f : 1.875f);
          const vec3 want = opaque ? vec3(0) : volumeT * vec3(.8f, .5f, .25f);
          for (bool quality : {false, true}) {
            p.quality = quality;
            p.draws = inside ? 3 : 4;
            const auto got = trace(quality && !opaque ? n : 1);
            bool pass =
                glm::all(glm::lessThanEqual(glm::abs(got - want), vec3(.01f)));
            // No second jitter on other occurrences' boundaries or prefix
            // replay.
            if (!quality && !opaque)
              pass &= readings[0].expectedDraws;
            if (!pass)
              std::cerr << "shadow quality=" << quality
                        << " replay=" << overflow << " opaque=" << opaque
                        << " end=" << end << ": got " << got.x << ',' << got.y
                        << ',' << got.z << " expected " << want.x << ','
                        << want.y << ',' << want.z << '\n';
            ok &= pass;
          }
        }
      }
    }
  }
  require(ok, "shadow transmission or once-only RNG consumption");

  // A step in the extinction at z=1.5 distinguishes the shadow sampling
  // control from the camera's rate. At h=2 only one sample is taken: it
  // sees either vacuum or opacity .75, weighted by the legacy full step.
  p.ao = p.quality = p.opaque = false;
  p.limit = 3.f;
  const Medium step{1, 2, 0.f, 1.f / 512, 2, true, 4};
  scene({step});
  const float fine = trace(1).x / .8f;
  scene({step}, 1024.f);
  const float coarse = trace(1).x / .8f;
  require(std::abs(fine - .5f) <= .01f
          && (std::abs(coarse - 1.f) <= .01f
              || std::abs(coarse - .0625f) <= .01f),
      "shadow sampling rate ignored");
}

void runMarchFixture(OptixDeviceContext ctx,
    Storage &store,
    OptixPipeline pipeline,
    const OptixShaderBindingTable &sbt,
    bool secondary)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float values[] = {0, 1, 0, 1, 0, 1, 0, 1};
  // The ray sees NaN at x=.25, but the same macrocell also contains matter.
  const float holes[] = {nan, 1, nan, 1, nan, 1, nan, 1};
  Texture gradient(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      values,
      2 * sizeof(float),
      false);
  Texture hole(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      holes,
      2 * sizeof(float),
      false);
  const float edge[] = {0, nan, 0, nan, 0, nan, 0, nan};
  const float yValues[] = {0, 0, 1, 1, 0, 0, 1, 1};
  Texture boundary(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      edge,
      2 * sizeof(float),
      false);
  Texture yGradient(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      yValues,
      2 * sizeof(float),
      false);
  const float zValues[] = {0, 0, 0, 0, 1, 1, 1, 1};
  Texture zStep(cudaCreateChannelDesc<float>(),
      {2, 2, 2},
      zValues,
      2 * sizeof(float),
      false);
  const float4 bins[] = {{0, 0, 1, 0}, {0, 0, 1, .75f}};
  Texture lut(
      cudaCreateChannelDesc<float4>(), {2, 0, 0}, bins, sizeof(bins), true);
  const cudaTextureObject_t textures[] = {gradient.object,
      hole.object,
      boundary.object,
      yGradient.object,
      zStep.object};
  SpatialFieldGPUData fields[5]{};
  for (int i = 0; i < 5; ++i) {
    auto &f = fields[i];
    f.samplerCallableIndex = Slot::SpatialFieldSamplerRegular;
    f.grid.dims = ivec3(1);
    f.roi = f.grid.objectBounds = {vec3(0), vec3(1)};
    auto &d = f.data.structuredRegular;
    d = {};
    d.texObj = textures[i];
    d.invSpacing = vec3(1);
    d.dims = ivec3(2);
  }
  const OptixAabb aabb{0, 0, 0, 1, 1, 1};
  auto addr = store.upload(&aabb);
  unsigned flags = OPTIX_GEOMETRY_FLAG_NONE;
  OptixBuildInput box{};
  box.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
  box.customPrimitiveArray.aabbBuffers = &addr;
  box.customPrimitiveArray.numPrimitives =
      box.customPrimitiveArray.numSbtRecords = 1;
  box.customPrimitiveArray.flags = &flags;
  const auto gas = build(ctx, store, box);
  FrameGPUData frame{};
  frame.registry.fields =
      reinterpret_cast<SpatialFieldGPUData *>(store.upload(fields, 5));
  const float2 bounds{0, secondary ? .75f : 1.f};
  auto boundsPtr = reinterpret_cast<float2 *>(store.upload(&bounds));
  Params p{};
  if (!secondary)
    p.appearance = reinterpret_cast<AppearanceOutput *>(
        store.allocate(sizeof(AppearanceOutput)));
  OptixTraversableHandle triangle{};
  if (secondary) {
    const float3 verts[] = {{-1, -1, 0}, {2, -1, 0}, {-1, 2, 0}};
    auto vertices = store.upload(verts, 3);
    OptixBuildInput tri{};
    tri.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    tri.triangleArray.vertexBuffers = &vertices;
    tri.triangleArray.numVertices = 3;
    tri.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    tri.triangleArray.flags = &flags;
    tri.triangleArray.numSbtRecords = 1;
    triangle = build(ctx, store, tri);
  }
  auto scene = [&](std::vector<Medium> media, float inverseShadowRate = 1.f) {
    if (secondary)
      frame.renderer.params.interactive.inverseVolumeSamplingRateShadows =
          inverseShadowRate;
    std::vector<OptixInstance> instances;
    std::vector<VolumeGPUData> volumes;
    std::vector<InstanceVolumeGPUData> placements;
    for (auto m : media) {
      const int index = volumes.size();
      auto &v = volumes.emplace_back();
      v.id = 100 - m.key - m.binding;
      v.bounds = {{0, 0, m.supportLo}, {1, 1, m.supportHi}};
      v.stepSize = m.step;
      v.type = VolumeType::TF1D;
      auto &tf = v.data.tf1d;
      v.field = m.field;
      if (m.field == 4) {
        tf.tfTex = lut.object;
        tf.valueRange = {0, 1};
      }
      tf.opacityBounds = boundsPtr;
      tf.oneOverUnitDistance = 1.f / m.unitDistance;
      tf.uniformOpacity = m.alpha;
      tf.uniformColor = m.blue ? vec3(0, 0, 1) : vec3(1, 0, 0);
      if (m.physical) {
        v.type = VolumeType::PRINCIPLED;
        v.data.principled = {};
        v.data.principled.density = 1.f;
        v.data.principled.scattering = vec3(0, .5f, 0);
        v.data.principled.globalDensityMax = 1.f;
      }
      auto &iv = placements.emplace_back();
      iv.id = 200 - m.key;
      iv.placement = m.key;
      VolumeBindingGPUData binding{index, m.binding};
      iv.bindings =
          reinterpret_cast<VolumeBindingGPUData *>(store.upload(&binding));
      iv.worldToObject = mat3x4(1.f);
      iv.worldToObject[2][2] = 1.f / (m.hi - m.lo);
      auto &inst = instances.emplace_back();
      inst.instanceId = index;
      inst.sbtOffset = SBT_VOLUME_OFFSET;
      inst.visibilityMask = VISRTX_MASK_VOLUME;
      inst.transform[0] = inst.transform[5] = 1;
      inst.transform[10] = m.hi - m.lo;
      inst.transform[11] = m.lo;
      if (m.rotate) {
        // Turn local +x onto world +z before scaling along the world ray.
        inst.transform[0] = inst.transform[10] = 0;
        inst.transform[2] = -1;
        inst.transform[3] = 1;
        inst.transform[8] = m.hi - m.lo;
        iv.worldToObject[0] = vec4(0, 0, 1.f / (m.hi - m.lo), 0);
        iv.worldToObject[2] = vec4(-1, 0, 0, 1);
      }
      inst.traversableHandle = gas;
    }
    if (secondary) {
      OptixInstance blocker{};
      blocker.transform[0] = blocker.transform[5] = blocker.transform[10] = 1;
      blocker.transform[11] = .5f;
      blocker.visibilityMask = VISRTX_MASK_GEOMETRY;
      blocker.sbtOffset = SBT_TRIANGLE_OFFSET;
      blocker.traversableHandle = triangle;
      instances.push_back(blocker);
      if (!media.empty()) {
        // Mask, not hit program, must exclude this from shadows AND AO.
        blocker.transform[11] = .1f;
        blocker.visibilityMask = VISRTX_MASK_LIGHT_PROXY_HIDDEN;
        instances.push_back(blocker);
      }
    }
    frame.registry.volumes = volumes.empty()
        ? nullptr
        : reinterpret_cast<VolumeGPUData *>(
              store.upload(volumes.data(), volumes.size()));
    frame.world.volumeInstances = placements.empty()
        ? nullptr
        : reinterpret_cast<InstanceVolumeGPUData *>(
              store.upload(placements.data(), placements.size()));
    frame.world.numVolumeInstances = placements.size();
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        store.upload(instances.data(), instances.size());
    input.instanceArray.numInstances = instances.size();
    frame.world.worldTraversable = build(ctx, store, input);
    p.frame = reinterpret_cast<FrameGPUData *>(store.upload(&frame));
  };
  if (secondary) {
    runSecondary(store, pipeline, sbt, p, scene);
    return;
  }
  auto trace = [&](float end, unsigned draws, bool legacy = false) {
    p.limit = end;
    p.legacy = legacy;
    p.draws = draws;
    check(optixLaunch(
        pipeline, nullptr, store.upload(&p), sizeof(p), &sbt, 1, 1, 1));
    AppearanceOutput out;
    check(cudaMemcpy(&out, p.appearance, sizeof(out), cudaMemcpyDeviceToHost));
    if (!p.unitLight && out.state != out.expectedState)
      std::cerr << "trace end=" << end << " alpha=" << out.alpha
                << " depth=" << out.depth << " expected draws=" << draws << '\n';
    require(p.unitLight || out.state == out.expectedState,
        "unexpected appearance RNG consumption");
    return out;
  };
  auto close = [](float actual, float expected) {
    return std::abs(actual - expected) <= .01f;
  };
  Medium a{1, 2, .5f, 1.f / 256, 2}, b{1, 2, .75f, 1.f / 512, 3, true, 3};
  auto later = b;
  later.lo = 3;
  later.hi = 4;
  scene({a, later});
  for (auto [end, draws] :
      {std::pair<float, unsigned>{.9f, 0}, {1.123f, 1}, {5.f, 2}}) {
    auto old = trace(end, draws, true), now = trace(end, draws);
    // Compare the payload fields, not struct padding (or tolerant floats).
    require(std::memcmp(&old.color.x, &now.color.x, 3 * sizeof(float)) == 0
            && std::memcmp(&old.normal.x, &now.normal.x, 3 * sizeof(float)) == 0
            && std::memcmp(&old.alpha, &now.alpha, sizeof(float)) == 0
            && std::memcmp(&old.depth, &now.depth, sizeof(float)) == 0
            && old.object == now.object && old.instance == now.instance
            && old.state == now.state && old.increment == now.increment,
        "isolated/empty/disjoint legacy parity");
  }
  for (bool swap : {false, true}) {
    scene(swap ? std::vector<Medium>{b, a} : std::vector<Medium>{a, b});
    auto out = trace(2, 1);
    require(close(out.alpha, .875f) && close(out.color.x, .875f / 3)
            && close(out.color.z, .875f * 2 / 3) && out.object == 97
            && out.instance == 197 && out.normal == vec3(0, -1, 0),
        "weighted overlap and strongest extinction");
  }
  // The lower occurrence key need not start first. Red spans [0,3];
  // blue shares [1,2]. Both have sigma=ln(2), so the three unit spans
  // deposit 1/2 red, 3/16 of each color, then 1/16 red.
  for (bool innerKeyFirst : {true, false}) {
    Medium outer{0, 3, .5f, .125f, innerKeyFirst ? 3u : 2u};
    Medium inner{1, 2, .5f, .25f, innerKeyFirst ? 2u : 3u, true};
    for (bool innerListedFirst : {true, false}) {
      scene(innerListedFirst ? std::vector<Medium>{inner, outer}
                             : std::vector<Medium>{outer, inner});
      for (bool replay : {false, true}) {
        p.tiny = replay;
        const auto out = trace(3, 1);
        require(std::abs(out.alpha - 15.f / 16) < 1.e-5f
                && std::abs(out.color.x - .75f) < 1.e-5f
                && std::abs(out.color.z - 3.f / 16) < 1.e-5f
                && out.object == 100 - outer.key
                && out.instance == 200 - outer.key,
            "nested occurrence lost outer support or mixed contribution");
      }
    }
  }
  p.tiny = false;
  // The transformed blue field contributes only on its back half
  // [1.375,1.625]. Sampling in the red field's coordinates or ignoring its
  // texture transfer function changes both the color and optical depth.
  scene({a, Medium{1.125f, 1.625f, 0, 1.f / 512, 3, true, 4}});
  const auto textured = trace(2, 1);
  const float blue = std::pow(.5f, .375f) * (1 - std::pow(.125f, .25f)) * 2 / 3;
  const float alphaTexture = 1 - .5f * std::pow(.25f, .25f);
  require(close(textured.alpha, alphaTexture) && close(textured.color.z, blue)
          && close(textured.color.x, alphaTexture - blue),
      "transformed field and transfer function");
  // The isolated coarse cell samples the blue half, even when clipped.
  // A fine grid across the step must not average blue with the vacuum half.
  Medium coarseStep{1, 2, 0.f, 1.f, 2, true, 4};
  Medium insert{1.125f, 1.875f, 0.f, 1.f / 32, 3};
  for (float end : {2.f, 1.78f}) {
    scene({coarseStep});
    auto coarse = trace(end, 1);
    require(close(coarse.alpha, .75f) && close(coarse.color.z, .75f)
            && close(coarse.depth, 1 + (end - 1) * coarse.phase),
        "isolated coarse texture oracle");
    for (bool sparse : {false, true}) {
      insert.field = sparse ? 1 : 0;
      insert.alpha = sparse ? .95f : 0.f;
      scene({coarseStep, insert});
      for (bool replay : {false, true}) {
        p.tiny = replay;
        auto split = trace(end, 1);
        require(split.color == coarse.color && split.depth == coarse.depth
                && split.alpha == coarse.alpha && split.object == coarse.object
                && split.instance == coarse.instance
                && split.state == coarse.state,
            "fine null insert changed coarse textured optics or phase");
      }
      p.tiny = false;
    }
  }
  // The legacy jitter lands barely inside a partial final step and is the
  // only nonzero sample. Shrinking its jitter to fit the last cell would
  // sample the vacuum half and incorrectly classify the whole ray as null.
  coarseStep.step = .28f;
  scene({coarseStep});
  auto tail = trace(1.52f, 1);
  scene({coarseStep, insert});
  auto tailWithHole = trace(1.52f, 1);
  require(tail.alpha > .3f && tailWithHole.alpha == tail.alpha
          && tailWithHole.depth == tail.depth,
      "lost partial-step contributor");
  // An earlier genuinely mixed group has already committed the shared phase.
  // Here the next isolated jitter hits the final blue cell but the old
  // mixed jitter misses it. The null insert must not hide this contributor.
  auto frontA = a, frontB = b;
  frontA.lo = frontB.lo = .125f;
  frontA.hi = frontB.hi = .625f;
  coarseStep.step = .282f;
  scene({frontA, frontB, coarseStep});
  auto afterMixed = trace(1.504f, 2);
  scene({frontA, frontB, coarseStep, insert});
  auto afterMixedWithHole = trace(1.504f, 2);
  require(afterMixedWithHole.color == afterMixed.color
          && afterMixedWithHole.alpha == afterMixed.alpha
          && afterMixedWithHole.state == afterMixed.state,
      "null insert after mixing masked the next isolated jitter");
  coarseStep.step = 1.f;
  // A null support can geometrically connect two otherwise disjoint marches.
  // Neither isolated phase (nor the second march's incoming RNG) may change.
  scene({coarseStep, later});
  auto apart = trace(4, 2);
  Medium bridge{1.5f, 3.5f, .95f, .031f, 8, false, 1};
  scene({coarseStep, bridge, later});
  auto joined = trace(4, 2);
  require(apart.color == joined.color && apart.alpha == joined.alpha
          && apart.state == joined.state && apart.depth == joined.depth,
      "null support joined disjoint optical components");
  // The preview opacity cutoff must not move to an artificial null boundary
  // even when the two real contributors already form a mixed component.
  Medium denseA{1, 2, .99f, .6f, 1}, denseB{1, 2, .99f, .6f, 2, true};
  scene({denseA, denseB});
  auto dense = trace(2, 1);
  scene({denseA, denseB, insert});
  auto padded = trace(2, 1);
  require(dense.color == padded.color && dense.depth == padded.depth,
      "null support changed genuinely mixed cutoff");
  // Genuinely mixed: clipped width .6, not a full coarse step. The
  // coarse blue coefficient stays frozen while the rotated red grid advances.
  Medium rotated{.8f, 2.8f, .5f, .07f, 4};
  rotated.rotate = true;
  scene({rotated, coarseStep});
  p.lower = 1.2f;
  p.prefix = true;
  auto clipped = trace(1.8f, 1);
  p.prefix = false;
  float clippedAlpha = 1 - std::pow(.125f, .6f);
  require(close(clipped.alpha, clippedAlpha)
          && close(clipped.color.z, clippedAlpha * 2 / 3)
          && close(clipped.color.x, clippedAlpha / 3) && clipped.object == 98
          && std::abs(clipped.depth - (1.2 - std::log(.99) / std::log(8.)))
              < 2.e-6
          && std::abs(clipped.totalTau - .3 * std::log(8.)) < 2.e-6
          && std::abs(clipped.memberTau - .3 * std::log(4.)) < 2.e-6,
      "rotated mixed clip did not integrate frozen coefficients over actual widths");
  // Rotate the blue texture itself: along this clip world z is still in
  // the vacuum half, while local z = 1 - world x is fixed at .75.
  coarseStep.rotate = true;
  scene({coarseStep, rotated});
  p.lower = 1.05f;
  auto turned = trace(1.4f, 1);
  const float turnedAlpha = 1 - std::pow(.125f, .35f);
  require(close(turned.alpha, turnedAlpha)
          && close(turned.color.z, turnedAlpha * 2 / 3) && turned.object == 98,
      "rotated texture sampled in world coordinates");
  p.lower = 0;
  b.alpha = .5f;
  scene({b, a});
  auto tie = trace(2, 1);
  require(
      tie.object == 98 && tie.instance == 198 && tie.normal == vec3(-1, 0, 0),
      "extinction tie must choose least occurrence key");
  for (auto invalid :
      {0.f, -1.f, nan, std::numeric_limits<float>::infinity()}) {
    b.step = invalid;
    scene({b, a});
    auto out = trace(2, 1);
    require(close(out.alpha, .5f) && out.color.z == 0 && out.object == 98,
        "invalid spacing contributed");
  }
  b.step = a.step;
  b.field = 1;
  scene({a, b});
  auto holeOut = trace(2, 1);
  require(close(holeOut.alpha, .5f) && holeOut.color.z == 0,
      "NaN field contributed");
  a.field = 2;
  scene({a, b});
  auto edgeOut = trace(2, 1);
  require(close(edgeOut.alpha, .5f),
      "finite sample adjacent to hole lost coverage");
  require(edgeOut.normal == vec3(0),
      "finite sample adjacent to a NaN must not publish a NaN normal");
  a.field = 0;
  a.alpha = 0;
  scene({a, b});
  auto empty = trace(2, 0);
  require(empty.alpha == 0 && empty.color == vec3(0) && empty.object == ~0u,
      "zero extinction");
  a.alpha = .005f;
  scene({a, b});
  auto thin = trace(2, 1);
  require(thin.alpha > 0 && thin.alpha <= .01f && thin.object == ~0u
          && thin.depth > 2,
      "no threshold crossing");
  a.alpha = 1;
  a.unitDistance = 100;
  b.field = 0;
  b.alpha = .125f;
  scene({a, b});
  require(close(trace(2, 1).alpha, 1 - .875f * std::pow(0x1p-24, .01)),
      "finite opacity-one extinction ceiling");
  // Two disjoint mixed components must share one phase, not consume one per
  // active set or component. Check both opacity stopping conventions.
  a = {1, 2, .9f, 1.f / 256, 2};
  b = {1, 2, .95f, 1.f / 256, 3, true};
  auto c = a, d = b;
  c.lo = d.lo = 3;
  c.hi = d.hi = 4;
  c.key = 4;
  d.key = 5;
  scene({a, b, c, d});
  require(std::abs(trace(4, 1).alpha - .995f) < .0001f,
      ".99 stop between segments");
  b.alpha = .995f;
  scene({a, b});
  require(trace(2, 1).alpha == 1.f, ".999 snap within a segment");
  a.alpha = b.alpha = c.alpha = d.alpha = .125f;
  scene({a, b, c, d});
  require(close(trace(4, 1).alpha, 1 - std::pow(.875f, 4)),
      "one phase across disjoint mixed components");
  // Rotation puts the pencil ray on the dense side of the z step. The
  // unit light records the actual connection (no stochastic shadow noise).
  Medium cloud{1, 2, 0.f, .75f, 2, false, 4};
  cloud.physical = cloud.rotate = true;
  p.unitLight = true;
  scene({cloud});
  const auto alone = trace(2, 0);
  require(alone.connections == 1 && alone.radiance.y > 0.f,
      "isolated native proposal did not reach the unit light");
  Medium absorber{1, 2, .5f, .25f, 3};
  for (bool hole : {true, false}) {
    absorber.field = hole ? 1 : 0;
    scene({cloud, absorber});
    const auto withTF = trace(2, 0);
    const float otherT = hole ? 1.f : std::exp2(1.f - alone.connectionT);
    require(withTF.connections == 1 && withTF.connectionT == alone.connectionT
            && withTF.state == alone.state
            && std::abs(withTF.radiance.y - alone.radiance.y * otherT) < 2.e-6f
            && (hole ? withTF.alpha == alone.alpha
                     : withTF.alpha > alone.alpha),
        "sole scatterer lost its proposal, RNG or other-medium prefix");
  }
  auto cloud2 = cloud;
  cloud2.key = 4;
  scene({cloud, absorber, cloud2});
  const auto triple = trace(2, 0);
  p.tiny = true;
  const auto replayTriple = trace(2, 0);
  require(triple.connections == 1 && replayTriple.connections == 1
          && triple.radiance == replayTriple.radiance
          && triple.connectionT == replayTriple.connectionT
          && triple.state == replayTriple.state,
      "mixed scattering proposal or connection budget differs on replay");
  p.tiny = false;
  auto backCloud = cloud, backTF = absorber;
  backCloud.lo = backTF.lo = 3;
  backCloud.hi = backTF.hi = 4;
  backCloud.key = 5;
  backTF.key = 6;
  scene({cloud, absorber, cloud2, backCloud, backTF});
  require(trace(4, 0).connections == 1,
      "mixed components did not share the segment's connection");
  p.unitLight = false;
  for (unsigned count : {8u, 9u, 12u}) {
    std::vector<Medium> many(count, Medium{1, 2, .125f, .13f, 0});
    for (unsigned i = 0; i < count; ++i) {
      many[i].binding = i;
      many[i].key = 0; // distinct bindings of the same placement
      many[i].blue = i % 2;
      many[i].step += .013f * i;
    }
    scene(many);
    p.tiny = false;
    auto in = trace(2, 1);
    p.tiny = true;
    auto replay = trace(2, 1);
    const float alpha = 1 - std::pow(.875f, count);
    const float blueShare = float(count / 2) / count;
    require(close(in.alpha, alpha) && close(in.color.z, alpha * blueShare)
            && close(in.color.x, alpha * (1 - blueShare)) && in.object == 100
            && in.color == replay.color && in.alpha == replay.alpha
            && in.depth == replay.depth && in.object == replay.object
            && in.instance == replay.instance && in.radiance == replay.radiance,
        "inline/replay coverage, color, radiance or identity");
    // A native scattering member supplies nonzero radiance via a unit light.
    // Only replay parity matters here, not the Task 2 proposal distribution.
    many.back().physical = true;
    many.back().field = 4;
    scene(many);
    p.unitLight = true;
    p.tiny = false;
    in = trace(2, 0);
    p.tiny = true;
    replay = trace(2, 0);
    require(in.radiance.y > 0.f && in.radiance == replay.radiance
            && in.state == replay.state && in.alpha == replay.alpha
            && in.object == replay.object && in.instance == replay.instance,
        "native mixed guide or optical output differs on replay");
    p.unitLight = false;
  }
}

void run(ProbeMode mode)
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
  auto pipeline = makePipeline(ctx, storage, sbt, mode);
  if (mode == ProbeMode::Appearance || mode == ProbeMode::Secondary) {
    runMarchFixture(ctx, storage, pipeline, sbt, mode == ProbeMode::Secondary);
    return;
  }
  if (mode == ProbeMode::Intervals) {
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
  vol.type = VolumeType::TF1D;
  vol.field = 0;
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
    const std::string arg = argc == 2 ? argv[1] : "";
    run(arg == "--intervals"        ? ProbeMode::Intervals
            : arg == "--appearance" ? ProbeMode::Appearance
            : arg == "--secondary"  ? ProbeMode::Secondary
                                    : ProbeMode::Mixed);
  } catch (const std::exception &e) {
    std::cerr << "MixedVolumeTrace: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
