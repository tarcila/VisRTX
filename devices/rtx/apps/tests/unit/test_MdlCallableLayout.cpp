// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "gpu/sbt.h"
#include "mdl/MdlCallablePrograms.h"
using namespace visrtx;
void require(bool ok, const char *why = "MDL callable section layout")
{
  if (!ok)
    throw std::runtime_error(why);
}
// Check the actual inputs to program-group creation and SBT packing, not just
// the index arithmetic. Some drivers accept descriptors with kind zero.
void checkSparsePrograms()
{
  const auto fixed = size_t(SbtCallableEntryPoints::Last);
  // Opaque identities: the descriptor builder never dereferences the handles.
  int builtin, surface, volume;
  const auto matte = reinterpret_cast<OptixModule>(&builtin);
  const auto s = reinterpret_cast<OptixModule>(&surface);
  const auto v = reinterpret_cast<OptixModule>(&volume);
  OptixProgramGroupDesc placeholder{};
  placeholder.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
  placeholder.callables.moduleDC = matte;
  placeholder.callables.entryFunctionNameDC = "__direct_callable__init";
  std::vector<OptixProgramGroupDesc> groups(fixed, placeholder);
  std::vector<size_t> records;
  // Released slot 0, live surfaces 1 and 2, volume activated only for 2.
  for (auto module : {OptixModule{}, s, s})
    appendMdlSurfaceCallables(groups, records, module);
  for (auto module : {OptixModule{}, OptixModule{}, v})
    appendMdlVolumeCallables(groups, records, module);

  for (const auto &g : groups)
    require(g.kind == OPTIX_PROGRAM_GROUP_KIND_CALLABLES && g.callables.moduleDC
            && g.callables.entryFunctionNameDC,
        "invalid callable descriptor in OptiX submission");
  require(records.size() == 3 * 9 + 3 * 5);
  auto checkBlock = [&](size_t begin, size_t end, OptixModule expected) {
    for (size_t i = begin; i < end; ++i)
      require(groups.at(records[i]).callables.moduleDC == expected,
          "wrong SBT header in sparse callable block");
  };
  checkBlock(0, 9, matte); // released surface
  checkBlock(9, 27, s); // two live surfaces
  checkBlock(27, 37, matte); // released and inactive volumes
  checkBlock(37, 42, v); // activated volume
  require(!std::strcmp(groups.at(records[18]).callables.entryFunctionNameDC,
      "__direct_callable__init"));
  require(!std::strcmp(groups.at(records[40]).callables.entryFunctionNameDC,
      "__direct_callable__volumePointEmission"));
  require(!std::strcmp(groups.at(records[41]).callables.entryFunctionNameDC,
      "__direct_callable__volumeAppearanceSample"));
}
int main()
{
  try {
    checkSparsePrograms();
    const uint32_t fixed = uint32_t(SbtCallableEntryPoints::Last);
    const uint32_t surface = uint32_t(SurfaceShaderEntryPoints::Count);
    const uint32_t volume = uint32_t(VolumeShaderEntryPoints::Count);
    using VolumeEntry = VolumeShaderEntryPoints;
    constexpr std::array volumeEntries{VolumeEntry::SampleDistance,
        VolumeEntry::RatioTrackTransmittance,
        VolumeEntry::RayMarchVolume,
        VolumeEntry::PointEmission,
        VolumeEntry::AppearanceSample};
    require(volume == volumeEntries.size());
    for (uint32_t n : {0u, 1u, 3u}) {
      const auto base = mdlVolumeCallableBase(n);
      require(base == fixed + n * surface);
      for (uint32_t slot = 0; slot < n; ++slot) {
        const auto s =
            mdlSurfaceCallableIndex(slot, SurfaceShaderEntryPoints::Initialize);
        require(s == fixed + slot * surface && s + surface <= base);
        for (uint32_t offset = 0; offset < volume; ++offset) {
          require(mdlVolumeCallableIndex(base, slot, volumeEntries[offset])
              == base + slot * volume + offset);
        }
      }
      require(mdlVolumeCallableBase(n + 1) == base + surface);
    }
    require(mdlSurfaceCallableIndex(~0u, SurfaceShaderEntryPoints::Initialize)
        == ~0u);
    require(
        mdlVolumeCallableIndex(~0u, 0, VolumeShaderEntryPoints::SampleDistance)
        == ~0u);
    require(mdlVolumeCallableIndex(
                fixed, ~0u, VolumeShaderEntryPoints::SampleDistance)
        == ~0u);
    puts("independent MDL surface/volume SBT sections: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
