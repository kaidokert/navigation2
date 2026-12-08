// Copyright (c) 2026, Open Navigation LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef NAV2_SMAC_PLANNER__DISTANCE_HEURISTIC_CACHE_HPP_
#define NAV2_SMAC_PLANNER__DISTANCE_HEURISTIC_CACHE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "nav2_smac_planner/constants.hpp"

namespace nav2_smac_planner
{

/**
 * @struct nav2_smac_planner::DistanceHeuristicCacheKey
 * @brief Exact parameter key identifying a precomputed SE(2) distance heuristic table.
 *
 * The analytic Dubins/Reeds-Shepp distance table depends only on grid-scaled
 * dimensions, motion model, angular bins, and minimum turning radius in cells.
 * Cache entries differ whenever a key field changes after conversion to grid
 * units (or when endianness or compiled OMPL version changes); configurations
 * that map to the same grid-unit key (for example, a 0.05 m map downsampled by
 * 2 and an undownsampled 0.10 m map with identical geometry) safely share the
 * same entry.
 */
struct DistanceHeuristicCacheKey
{
  float lookup_table_dim{0.0f};
  MotionModel motion_model{MotionModel::UNKNOWN};
  unsigned int dim_3_size{0u};
  float min_turning_radius{0.0f};
};

/**
 * @struct nav2_smac_planner::DistanceHeuristicCacheHeader
 * @brief Fixed 64-byte zero-padding binary header stored ahead of float32 entries.
 */
struct DistanceHeuristicCacheHeader
{
  char magic[8];
  uint32_t format_version;
  uint32_t endian_tag;
  uint32_t float_size;
  uint32_t ompl_version;
  uint32_t motion_model;
  uint32_t dim_3_size;
  uint32_t lookup_table_dim_bits;
  uint32_t min_turning_radius_bits;
  uint64_t entry_count;
  uint64_t payload_fnv1a;
  uint32_t payload_crc32;
  uint32_t header_crc32;
};

static_assert(
  sizeof(DistanceHeuristicCacheHeader) == 64u,
  "DistanceHeuristicCacheHeader must remain 64 bytes with zero padding");
static_assert(
  std::is_trivially_copyable_v<DistanceHeuristicCacheHeader>,
  "DistanceHeuristicCacheHeader must be trivially copyable");
static_assert(
  std::is_standard_layout_v<DistanceHeuristicCacheHeader>,
  "DistanceHeuristicCacheHeader must be standard layout for offsetof");
static_assert(
  offsetof(DistanceHeuristicCacheHeader, header_crc32) == 60u,
  "header_crc32 must occupy the final 4 bytes of DistanceHeuristicCacheHeader");
static_assert(
  std::numeric_limits<float>::is_iec559,
  "Distance heuristic disk cache requires IEEE-754 float32");

enum class DistanceHeuristicCacheStatus
{
  HIT = 0,
  MISS,
  INVALID,
  IO_ERROR
};

/**
 * @brief Return the compiled OMPL version integer embedded into cache keys/headers.
 */
uint32_t distanceHeuristicCacheOmplVersion();

/**
 * @brief Compute IEEE CRC32 and 64-bit FNV-1a checksums over a byte buffer.
 */
void computeDistanceHeuristicChecksums(
  const void * data,
  size_t byte_count,
  uint32_t & crc32_out,
  uint64_t & fnv1a_out);

/**
 * @brief Compute exact entry count for a cache key, or 0 if invalid/overflowing.
 */
size_t distanceHeuristicExpectedEntryCount(const DistanceHeuristicCacheKey & key);

/**
 * @brief Build the deterministic on-disk cache path for a key inside cache_dir.
 *        Returns an empty path if cache_dir is empty or the key is invalid.
 */
std::filesystem::path distanceHeuristicCacheFilePath(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key);

/**
 * @brief Validate and load a persisted distance heuristic table from disk.
 *
 * Leaves table_out untouched on any non-HIT return status.
 */
DistanceHeuristicCacheStatus loadDistanceHeuristicCache(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  size_t expected_entries,
  std::vector<float> & table_out,
  std::string & detail_out);

/**
 * @brief Atomically write a distance heuristic table to cache_dir.
 *
 * Uses a unique temporary file in cache_dir, fsyncs, and atomically renames.
 * Never throws; returns false and populates detail_out on failure.
 */
bool saveDistanceHeuristicCache(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  const std::vector<float> & table,
  std::string & detail_out);

}  // namespace nav2_smac_planner

#endif  // NAV2_SMAC_PLANNER__DISTANCE_HEURISTIC_CACHE_HPP_
