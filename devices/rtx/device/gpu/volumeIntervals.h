// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu/intersectRay.h"

namespace visrtx {

struct VolumeInterval
{
  VolumeOccurrenceKey key;
  float lo, hi;
  VolumeHit hit;
};

namespace detail {

enum class IntervalOp
{
  Collect,
  NextBoundary,
  NextMember
};

// Each operation is an order-independent reduction over the original clipped
// ray. Nothing here consumes random numbers or commits a traversal hit.
struct IntervalQuery
{
  IntervalOp op;
  float cursor{}, endpoint{}, boundary{};
  VolumeInterval *list{};
  int capacity{}, count{};
  bool overflow{}, hasAfter{}, found{};
  VolumeOccurrenceKey after{};
  VolumeInterval member{};
};

VISRTX_DEVICE void reduceInterval(IntervalQuery &q, const VolumeInterval &v)
{
  switch (q.op) {
  case IntervalOp::Collect:
    if (q.count < q.capacity)
      q.list[q.count++] = v;
    else
      q.overflow = true;
    break;
  case IntervalOp::NextBoundary:
    if (v.lo > q.cursor)
      q.boundary = fminf(q.boundary, v.lo);
    if (v.hi > q.cursor)
      q.boundary = fminf(q.boundary, v.hi);
    break;
  case IntervalOp::NextMember:
    if (v.lo <= q.cursor && q.cursor < v.hi && (!q.hasAfter || q.after < v.key)
        && (!q.found || v.key < q.member.key)) {
      q.member = v;
      q.found = true;
    }
    break;
  }
}

struct IntervalSource
{
  ScreenSample &ss;
  Ray ray;
  const VolumeInterval *list;
  int count;

  VISRTX_DEVICE void query(IntervalQuery &q) const;
  VISRTX_DEVICE float nextBoundary(float cursor) const;
};

VISRTX_DEVICE void IntervalSource::query(IntervalQuery &q) const
{
  if (list) {
    for (int i = 0; i < count; ++i)
      reduceInterval(q, list[i]);
  } else {
    q.endpoint = ray.t.upper;
    intersectVolume(ss,
        ray,
        SBT_VOLUME_INTERVAL_RAY,
        &q,
        OPTIX_RAY_FLAG_ENFORCE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
  }
}

VISRTX_DEVICE float IntervalSource::nextBoundary(float cursor) const
{
  IntervalQuery q{IntervalOp::NextBoundary};
  q.cursor = cursor;
  q.boundary = ray.t.upper;
  query(q);
  return q.boundary;
}

// The inline list is sorted once by key. Marchers can replay its active
// members in a single linear scan for each sample; no tracing or re-sorting.
struct MemberCursor
{
  const IntervalSource &src;
  float t;
  int index{};
  bool hasLast{};
  VolumeOccurrenceKey last{};

  VISRTX_DEVICE bool next(VolumeInterval &out);
};

VISRTX_DEVICE bool MemberCursor::next(VolumeInterval &out)
{
  if (src.list) {
    while (index < src.count) {
      const auto &v = src.list[index++];
      if (v.lo <= t && t < v.hi && (!hasLast || last < v.key)) {
        last = v.key;
        hasLast = true;
        out = v;
        return true;
      }
    }
    return false;
  }
  IntervalQuery q{IntervalOp::NextMember};
  q.cursor = t;
  q.hasAfter = hasLast;
  q.after = last;
  src.query(q);
  if (!q.found)
    return false;
  last = q.member.key;
  hasLast = true;
  out = q.member;
  return true;
}

enum class Membership
{
  Same,
  Connected,
  Disjoint
};

// Merge two sorted streams. A shared key carries a component across a
// boundary; two unrelated volumes that merely touch are still isolated.
VISRTX_DEVICE Membership compareMembership(
    const IntervalSource &src, float left, float right)
{
  VolumeInterval a, b;
  MemberCursor lhs{src, left}, rhs{src, right};
  bool hasA = lhs.next(a), hasB = rhs.next(b);
  bool common = false, different = false;
  while (hasA && hasB) {
    if (a.key < b.key) {
      different = true;
      hasA = lhs.next(a);
    } else if (b.key < a.key) {
      different = true;
      hasB = rhs.next(b);
    } else {
      common = true;
      hasA = lhs.next(a);
      hasB = rhs.next(b);
    }
    if (common && different)
      return Membership::Connected;
  }
  if (!different && !hasA && !hasB)
    return Membership::Same;
  return common ? Membership::Connected : Membership::Disjoint;
}

} // namespace detail

// Valid for the duration of the segment visitor. Each call starts at the
// smallest active occurrence again, without retaining a variable-sized set.
struct ActiveVolumes
{
  const detail::IntervalSource &source;
  float lo, hi;

  template <typename Visitor>
  VISRTX_DEVICE void forEach(Visitor &&visit) const;
};

template <typename Visitor>
VISRTX_DEVICE void ActiveVolumes::forEach(Visitor &&visit) const
{
  VolumeInterval v;
  detail::MemberCursor cursor{source, lo};
  while (cursor.next(v)) {
    v.lo = lo;
    v.hi = hi;
    v.hit.localRay.t = {lo, hi};
    visit(v);
  }
}

// Visit maximal half-open segments with constant membership. Return false
// from visit(mixedComponent, lo, hi, active) to stop (e.g. opaque already).
// Inline capacity changes cost only. On overflow the prefix is never visited.
template <int Capacity = 8, typename Visitor>
VISRTX_DEVICE void forEachActiveSegment(
    ScreenSample &ss, Ray clipped, Visitor &visit)
{
  using namespace detail;
  static_assert(Capacity > 0, "positive interval capacity required");
  const auto &world = ss.frameData->world;
  if (!(clipped.t.lower < clipped.t.upper) || !world.worldTraversable
      || !world.numVolumeInstances)
    return;
  VolumeInterval list[Capacity];
  IntervalSource src{ss, clipped, nullptr, 0};
  IntervalQuery collect{IntervalOp::Collect};
  collect.list = list;
  collect.capacity = Capacity;
  src.query(collect);
  if (!collect.count)
    return;
  if (!collect.overflow) {
    for (int i = 1; i < collect.count; ++i) {
      auto v = list[i];
      int j = i;
      while (j && v.key < list[j - 1].key) {
        list[j] = list[j - 1];
        --j;
      }
      list[j] = v;
    }
    src.list = list;
    src.count = collect.count;
  }

  bool connectedBefore = false;
  for (float lo = clipped.t.lower; lo < clipped.t.upper;) {
    float hi = src.nextBoundary(lo);
    MemberCursor members{src, lo};
    VolumeInterval member;
    if (!members.next(member)) {
      lo = hi;
      connectedBefore = false;
      continue;
    }
    Membership edge = Membership::Disjoint;
    while (hi < clipped.t.upper) {
      edge = compareMembership(src, lo, hi);
      if (edge != Membership::Same)
        break;
      hi = src.nextBoundary(hi);
    }
    // Look through redundant boundaries before publishing a single-active
    // fringe: a nested medium starting at hi makes that fringe mixed too.
    const bool connectedAfter = edge == Membership::Connected;
    const bool mixed =
        connectedBefore || connectedAfter || members.next(member);
    if (!visit(mixed, lo, hi, ActiveVolumes{src, lo, hi}))
      return;
    connectedBefore = connectedAfter;
    lo = hi;
  }
}

} // namespace visrtx
