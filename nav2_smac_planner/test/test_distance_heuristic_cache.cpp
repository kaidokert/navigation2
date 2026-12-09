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

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"
#include "nav2_smac_planner/distance_heuristic_cache.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/types.hpp"

namespace
{

using nav2_smac_planner::DistanceHeuristicCacheHeader;
using nav2_smac_planner::DistanceHeuristicCacheKey;
using nav2_smac_planner::DistanceHeuristicCacheStatus;
using nav2_smac_planner::MotionModel;
using nav2_smac_planner::NodeHybrid;
using nav2_smac_planner::SearchInfo;

class ScopedTempDir
{
public:
  explicit ScopedTempDir(const std::string & prefix)
  {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
#ifndef _WIN32
    const int64_t pid = static_cast<int64_t>(::getpid());
#else
    const int64_t pid = 0;
#endif
    path_ = std::filesystem::temp_directory_path() /
      (prefix + "_" + std::to_string(pid) + "_" + std::to_string(now));
    std::filesystem::create_directories(path_);
  }

  ~ScopedTempDir()
  {
    std::error_code ec;
#ifndef _WIN32
    ::chmod(path_.c_str(), 0755);
#endif
    std::filesystem::remove_all(path_, ec);
  }

  const std::filesystem::path & path() const {return path_;}

private:
  std::filesystem::path path_;
};

std::vector<std::filesystem::path> listFiles(const std::filesystem::path & dir)
{
  std::vector<std::filesystem::path> out;
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) {
    return out;
  }
  for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
    out.push_back(entry.path());
  }
  return out;
}

void recomputeHeaderCrc(DistanceHeuristicCacheHeader & header)
{
  uint64_t ignored_fnv = 0u;
  nav2_smac_planner::computeDistanceHeuristicChecksums(
    &header,
    offsetof(DistanceHeuristicCacheHeader, header_crc32),
    header.header_crc32,
    ignored_fnv);
}

void rewriteValidCacheWithMutatedEntry(
  const std::filesystem::path & file_path,
  size_t entry_index,
  float new_value)
{
  std::ifstream in(file_path, std::ios::binary);
  ASSERT_TRUE(in.is_open());
  DistanceHeuristicCacheHeader header{};
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  ASSERT_TRUE(static_cast<bool>(in));
  std::vector<float> payload(static_cast<size_t>(header.entry_count));
  in.read(
    reinterpret_cast<char *>(payload.data()),
    static_cast<std::streamsize>(payload.size() * sizeof(float)));
  ASSERT_TRUE(static_cast<bool>(in));
  in.close();

  ASSERT_LT(entry_index, payload.size());
  payload[entry_index] = new_value;

  nav2_smac_planner::computeDistanceHeuristicChecksums(
    payload.data(),
    payload.size() * sizeof(float),
    header.payload_crc32,
    header.payload_fnv1a);
  recomputeHeaderCrc(header);

  std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.is_open());
  out.write(reinterpret_cast<const char *>(&header), sizeof(header));
  out.write(
    reinterpret_cast<const char *>(payload.data()),
    static_cast<std::streamsize>(payload.size() * sizeof(float)));
  out.flush();
  ASSERT_TRUE(static_cast<bool>(out));
}

template<typename HeaderMutator>
void rewriteCacheHeader(
  const std::filesystem::path & file_path,
  HeaderMutator mutator)
{
  std::ifstream in(file_path, std::ios::binary);
  ASSERT_TRUE(in.is_open());
  DistanceHeuristicCacheHeader header{};
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  ASSERT_TRUE(static_cast<bool>(in));
  std::vector<float> payload(static_cast<size_t>(header.entry_count));
  in.read(
    reinterpret_cast<char *>(payload.data()),
    static_cast<std::streamsize>(payload.size() * sizeof(float)));
  ASSERT_TRUE(static_cast<bool>(in));
  in.close();

  mutator(header);

  std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.is_open());
  out.write(reinterpret_cast<const char *>(&header), sizeof(header));
  out.write(
    reinterpret_cast<const char *>(payload.data()),
    static_cast<std::streamsize>(payload.size() * sizeof(float)));
  out.flush();
  ASSERT_TRUE(static_cast<bool>(out));
}

}  // namespace

TEST(DistanceHeuristicCacheTest, default_disabled_does_not_persist_or_load_disk)
{
  ScopedTempDir cwd_tmp("smac_dh_disabled_cwd");
  struct ScopedCwd
  {
    std::filesystem::path prev;
    explicit ScopedCwd(const std::filesystem::path & next)
    : prev(std::filesystem::current_path())
    {
      std::filesystem::current_path(next);
    }
    ~ScopedCwd()
    {
      std::error_code ec;
      std::filesystem::current_path(prev, ec);
    }
  } cwd_guard(cwd_tmp.path());

  NodeHybrid::clearDistanceHeuristicMemoryCache();
  SearchInfo info;
  info.minimum_turning_radius = 6.0f;
  ASSERT_TRUE(info.distance_heuristic_cache_dir.empty());

  unsigned int size_x = 100u;
  unsigned int size_y = 100u;
  unsigned int bins = 36u;
  const DistanceHeuristicCacheKey key{25.0f, MotionModel::REEDS_SHEPP, bins, 6.0f};
  EXPECT_TRUE(nav2_smac_planner::distanceHeuristicCacheFilePath("", key).empty());
  std::vector<float> out;
  std::string detail;
  EXPECT_EQ(
    nav2_smac_planner::loadDistanceHeuristicCache(
      "", key, nav2_smac_planner::distanceHeuristicExpectedEntryCount(key), out, detail),
    DistanceHeuristicCacheStatus::MISS);

  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, size_x, size_y, bins, info);
  NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_TRUE(listFiles(cwd_tmp.path()).empty());
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      "", key, NodeHybrid::dist_heuristic_lookup_table, detail));
  const float h_first = NodeHybrid::getDistanceHeuristic(
    NodeHybrid::Coordinates(53.0f, 52.0f, 4.0f),
    NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
    1.0f);
  EXPECT_GT(h_first, 0.0f);

  // Repeat without clearing RAM stays in-memory.
  NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::MEMORY_ACTIVE);

  // Clearing RAM and recomputing with empty dir must remain COMPUTED (no hidden default dir).
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_TRUE(listFiles(cwd_tmp.path()).empty());
  EXPECT_FLOAT_EQ(
    NodeHybrid::getDistanceHeuristic(
      NodeHybrid::Coordinates(53.0f, 52.0f, 4.0f),
      NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
      1.0f),
    h_first);
}

TEST(DistanceHeuristicCacheTest, cold_generate_persist_and_warm_reload_bit_exact)
{
  ScopedTempDir tmp("smac_dh_exact");
  const auto cache_dir = tmp.path() / "nested" / "cache";

  for (const MotionModel model : {MotionModel::REEDS_SHEPP, MotionModel::DUBIN}) {
    NodeHybrid::clearDistanceHeuristicMemoryCache();
    SearchInfo info;
    info.minimum_turning_radius = 8.0f;
    info.distance_heuristic_cache_dir = cache_dir.string();

    unsigned int size_x = 100u;
    unsigned int size_y = 100u;
    unsigned int bins = 36u;
    const float dim = 25.0f;
    NodeHybrid::initMotionModel(model, size_x, size_y, bins, info);
    NodeHybrid::precomputeDistanceHeuristic(dim, model, bins, info);
    ASSERT_EQ(
      NodeHybrid::getLastDistanceHeuristicLoadSource(),
      NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);

    const DistanceHeuristicCacheKey key{dim, model, bins, 8.0f};
    const auto expected_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
      cache_dir.string(), key);
    ASSERT_TRUE(std::filesystem::is_regular_file(expected_file));

    const size_t expected_entries = nav2_smac_planner::distanceHeuristicExpectedEntryCount(key);
    ASSERT_EQ(NodeHybrid::dist_heuristic_lookup_table.size(), expected_entries);
    EXPECT_EQ(
      std::filesystem::file_size(expected_file),
      sizeof(DistanceHeuristicCacheHeader) + expected_entries * sizeof(float));

    const std::vector<float> reference_table = NodeHybrid::dist_heuristic_lookup_table;
    const float h_pos_y = NodeHybrid::getDistanceHeuristic(
      NodeHybrid::Coordinates(53.0f, 54.0f, 5.0f),
      NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
      1.0f);
    const float h_neg_y = NodeHybrid::getDistanceHeuristic(
      NodeHybrid::Coordinates(47.0f, 46.0f, 31.0f),
      NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
      1.0f);
    const float h_out_of_window = NodeHybrid::getDistanceHeuristic(
      NodeHybrid::Coordinates(90.0f, 90.0f, 3.0f),
      NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
      0.0f);
    ASSERT_GT(h_pos_y, 0.0f);
    ASSERT_GT(h_neg_y, 0.0f);
    ASSERT_GT(h_out_of_window, 0.0f);

    // Clear BOTH in-memory tables AND state_space so disk reload must rebuild state_space too.
    NodeHybrid::clearDistanceHeuristicMemoryCache();
    NodeHybrid::motion_table.state_space.reset();
    ASSERT_TRUE(NodeHybrid::dist_heuristic_lookup_table.empty());
    ASSERT_EQ(NodeHybrid::motion_table.state_space, nullptr);

    NodeHybrid::precomputeDistanceHeuristic(dim, model, bins, info);
    EXPECT_EQ(
      NodeHybrid::getLastDistanceHeuristicLoadSource(),
      NodeHybrid::DistanceHeuristicLoadSource::DISK_CACHE);
    ASSERT_NE(NodeHybrid::motion_table.state_space, nullptr);
    ASSERT_EQ(NodeHybrid::dist_heuristic_lookup_table.size(), reference_table.size());
    EXPECT_EQ(
      std::memcmp(
        NodeHybrid::dist_heuristic_lookup_table.data(),
        reference_table.data(),
        reference_table.size() * sizeof(float)),
      0);

    // Hot-path queries (in-window mirrored/unmirrored and out-of-window OMPL fallback) match.
    EXPECT_FLOAT_EQ(
      NodeHybrid::getDistanceHeuristic(
        NodeHybrid::Coordinates(53.0f, 54.0f, 5.0f),
        NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
        1.0f),
      h_pos_y);
    EXPECT_FLOAT_EQ(
      NodeHybrid::getDistanceHeuristic(
        NodeHybrid::Coordinates(47.0f, 46.0f, 31.0f),
        NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
        1.0f),
      h_neg_y);
    EXPECT_FLOAT_EQ(
      NodeHybrid::getDistanceHeuristic(
        NodeHybrid::Coordinates(90.0f, 90.0f, 3.0f),
        NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
        0.0f),
      h_out_of_window);
  }

  // Exactly 2 files (REEDS_SHEPP + DUBIN), zero leftover .tmp files.
  EXPECT_EQ(listFiles(cache_dir).size(), 2u);
}

TEST(DistanceHeuristicCacheTest, falsifiable_sentinel_proves_disk_data_serves_hot_path)
{
  ScopedTempDir tmp("smac_dh_sentinel");
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  SearchInfo info;
  info.minimum_turning_radius = 6.0f;
  info.distance_heuristic_cache_dir = tmp.path().string();

  unsigned int size_x = 100u;
  unsigned int size_y = 100u;
  unsigned int bins = 36u;
  const float dim = 25.0f;
  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, size_x, size_y, bins, info);
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, info);
  ASSERT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);

  // Query pose relative to goal (50, 50, 0): dx = +3, dy = +2, theta = 4.
  const NodeHybrid::Coordinates query(53.0f, 52.0f, 4.0f);
  const NodeHybrid::Coordinates goal(50.0f, 50.0f, 0.0f);
  const float baseline_h = NodeHybrid::getDistanceHeuristic(query, goal, 1.0f);

  const int floored = static_cast<int>(std::floor(dim / 2.0f));
  const int ceiling = static_cast<int>(std::ceil(dim / 2.0f));
  const size_t probe_idx = static_cast<size_t>(
    ((3 + floored) * ceiling * static_cast<int>(bins)) +
    (2 * static_cast<int>(bins)) + 4);
  ASSERT_FLOAT_EQ(NodeHybrid::dist_heuristic_lookup_table[probe_idx], baseline_h);

  const DistanceHeuristicCacheKey key{dim, MotionModel::REEDS_SHEPP, bins, 6.0f};
  const auto cache_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
    tmp.path().string(), key);
  const float sentinel_h = baseline_h + 0.375f;
  rewriteValidCacheWithMutatedEntry(cache_file, probe_idx, sentinel_h);

  // If disk loading were bypassed or silently recomputed, hot-path getDistanceHeuristic
  // would return baseline_h instead of sentinel_h.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::DISK_CACHE);
  EXPECT_FLOAT_EQ(NodeHybrid::getDistanceHeuristic(query, goal, 1.0f), sentinel_h);
}

TEST(DistanceHeuristicCacheTest, key_changes_ram_cache_and_dynamic_dir_persistence)
{
  ScopedTempDir tmp("smac_dh_keys");
  const auto dir1 = tmp.path() / "dir1";
  const auto dir2 = tmp.path() / "dir2";
  NodeHybrid::clearDistanceHeuristicMemoryCache();

  auto populate = [&](
    const std::string & dir, float dim, MotionModel model, unsigned int bins, float radius) {
      SearchInfo info;
      info.minimum_turning_radius = radius;
      info.distance_heuristic_cache_dir = dir;
      NodeHybrid::precomputeDistanceHeuristic(dim, model, bins, info);
      const auto source = NodeHybrid::getLastDistanceHeuristicLoadSource();
      unsigned int sx = 100u;
      unsigned int sy = 100u;
      unsigned int b = bins;
      NodeHybrid::initMotionModel(model, sx, sy, b, info);
      return source;
    };

  // Start with empty cache_dir, compute two keys so both live in RAM (active + MEMORY_CACHE).
  EXPECT_EQ(
    populate("", 25.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(
    populate("", 25.0f, MotionModel::REEDS_SHEPP, 36u, 12.0f),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(listFiles(dir1).size(), 0u);

  // Enabling dir1 on the active key persists it immediately without OMPL recomputation.
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::REEDS_SHEPP, 36u, 12.0f),
    NodeHybrid::DistanceHeuristicLoadSource::MEMORY_ACTIVE);
  EXPECT_EQ(listFiles(dir1).size(), 1u);

  // Switching back to the RAM-cached key hits MEMORY_CACHE and also persists it to dir1.
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::MEMORY_CACHE);
  EXPECT_EQ(listFiles(dir1).size(), 2u);

  // Migrating cache_dir from dir1 -> dir2 persists the active key into dir2.
  EXPECT_EQ(
    populate(dir2.string(), 25.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::MEMORY_ACTIVE);
  EXPECT_EQ(listFiles(dir2).size(), 1u);

  // Distinct keys (dim, model, bins) all trigger COMPUTED and create distinct files in dir1.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  EXPECT_EQ(
    populate(dir1.string(), 27.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(listFiles(dir1).size(), 3u);

  NodeHybrid::clearDistanceHeuristicMemoryCache();
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::DUBIN, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(listFiles(dir1).size(), 4u);

  NodeHybrid::clearDistanceHeuristicMemoryCache();
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::REEDS_SHEPP, 72u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(listFiles(dir1).size(), 5u);

  // Verify original r=6 and r=12 keys reload from dir1 with distinct hot-path heuristics.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::REEDS_SHEPP, 36u, 12.0f),
    NodeHybrid::DistanceHeuristicLoadSource::DISK_CACHE);
  const float h_r12 = NodeHybrid::getDistanceHeuristic(
    NodeHybrid::Coordinates(53.0f, 52.0f, 18.0f),
    NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
    1.0f);

  NodeHybrid::clearDistanceHeuristicMemoryCache();
  EXPECT_EQ(
    populate(dir1.string(), 25.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f),
    NodeHybrid::DistanceHeuristicLoadSource::DISK_CACHE);
  const float h_r6 = NodeHybrid::getDistanceHeuristic(
    NodeHybrid::Coordinates(53.0f, 52.0f, 18.0f),
    NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
    1.0f);
  EXPECT_NE(h_r6, h_r12);

  // Locale safety: large bins values must not embed thousands separators in filenames.
  const DistanceHeuristicCacheKey big_bins_key{25.0f, MotionModel::REEDS_SHEPP, 1800u, 6.0f};
  const std::string filename = nav2_smac_planner::distanceHeuristicCacheFilePath(
    dir1.string(), big_bins_key).filename().string();
  EXPECT_EQ(filename.find(','), std::string::npos);
  EXPECT_NE(filename.find("_bins1800_"), std::string::npos);
}

TEST(DistanceHeuristicCacheTest, corrupt_or_mismatched_cache_falls_back_and_repairs)
{
  ScopedTempDir tmp("smac_dh_corrupt");
  NodeHybrid::clearDistanceHeuristicMemoryCache();

  SearchInfo info;
  info.minimum_turning_radius = 6.0f;
  info.distance_heuristic_cache_dir = tmp.path().string();
  unsigned int sx = 100u;
  unsigned int sy = 100u;
  unsigned int bins = 36u;
  const float dim = 25.0f;

  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, info);
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, info);
  const NodeHybrid::Coordinates query(53.0f, 52.0f, 4.0f);
  const NodeHybrid::Coordinates goal(50.0f, 50.0f, 0.0f);
  const float expected_h = NodeHybrid::getDistanceHeuristic(query, goal, 1.0f);

  const DistanceHeuristicCacheKey key{dim, MotionModel::REEDS_SHEPP, bins, 6.0f};
  const auto cache_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
    tmp.path().string(), key);
  ASSERT_TRUE(std::filesystem::is_regular_file(cache_file));
  const size_t expected_entries = nav2_smac_planner::distanceHeuristicExpectedEntryCount(key);

  auto verify_fallback_and_repair = [&](const std::string & expected_reason_substr) {
      std::vector<float> probe_out;
      std::string detail;
      const auto status = nav2_smac_planner::loadDistanceHeuristicCache(
        tmp.path().string(), key, expected_entries, probe_out, detail);
      EXPECT_EQ(status, DistanceHeuristicCacheStatus::INVALID) << "detail=" << detail;
      EXPECT_TRUE(probe_out.empty());
      EXPECT_NE(detail.find(expected_reason_substr), std::string::npos)
        << "Expected '" << expected_reason_substr << "' in '" << detail << "'";

      NodeHybrid::clearDistanceHeuristicMemoryCache();
      NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, info);
      EXPECT_EQ(
        NodeHybrid::getLastDistanceHeuristicLoadSource(),
        NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
      EXPECT_FLOAT_EQ(NodeHybrid::getDistanceHeuristic(query, goal, 1.0f), expected_h);

      // The recomputed cache must have atomically replaced the corrupted file.
      NodeHybrid::clearDistanceHeuristicMemoryCache();
      NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, info);
      EXPECT_EQ(
        NodeHybrid::getLastDistanceHeuristicLoadSource(),
        NodeHybrid::DistanceHeuristicLoadSource::DISK_CACHE);
      EXPECT_FLOAT_EQ(NodeHybrid::getDistanceHeuristic(query, goal, 1.0f), expected_h);
    };

  // 1. Single-bit flip in payload (CRC32 + FNV-1a mismatch).
  {
    std::fstream f(cache_file, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(f.is_open());
    f.seekg(static_cast<std::streamoff>(sizeof(DistanceHeuristicCacheHeader) + 16u));
    char byte = 0;
    f.read(&byte, 1);
    byte ^= 0x01;
    f.seekp(static_cast<std::streamoff>(sizeof(DistanceHeuristicCacheHeader) + 16u));
    f.write(&byte, 1);
    f.close();
    verify_fallback_and_repair("payload checksum mismatch");
  }

  // 2. Bad magic bytes in header.
  {
    std::fstream f(cache_file, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(f.is_open());
    f.seekp(0);
    f.write("BADMAGIC", 8);
    f.close();
    verify_fallback_and_repair("magic mismatch");
  }

  // 3. Corrupted header_crc32 with otherwise intact header and payload.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {h.header_crc32 ^= 0x01u;});
    verify_fallback_and_repair("header checksum mismatch");
  }

  // 4. Bad endian_tag (checked before format_version).
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.endian_tag = 0x04030201u;
        h.format_version = 999u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("endianness mismatch");
  }

  // 5. Bad format_version.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.format_version = 999u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("format version mismatch");
  }

  // 6. Bad float_size with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.float_size = 8u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("float size mismatch");
  }

  // 7. Bad ompl_version with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.ompl_version ^= 0x12345u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("header key mismatch");
  }

  // 8. Bad dim_3_size with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [bins](DistanceHeuristicCacheHeader & h) {
        h.dim_3_size = bins + 1u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("header key mismatch");
  }

  // 9. Bad lookup_table_dim_bits with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.lookup_table_dim_bits ^= 0x01u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("header key mismatch");
  }

  // 10. Bad min_turning_radius_bits with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.min_turning_radius_bits ^= 0x01u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("header key mismatch");
  }

  // 11. Bad entry_count with valid recomputed header_crc32.
  {
    rewriteCacheHeader(
      cache_file, [](DistanceHeuristicCacheHeader & h) {
        h.entry_count += 1u;
        recomputeHeaderCrc(h);
      });
    verify_fallback_and_repair("header key mismatch");
  }

  // 7. Truncated file.
  {
    const auto sz = std::filesystem::file_size(cache_file);
    std::filesystem::resize_file(cache_file, sz - 4u);
    verify_fallback_and_repair("unexpected file size");
  }

  // 8. Trailing extra bytes.
  {
    std::ofstream f(cache_file, std::ios::binary | std::ios::app);
    ASSERT_TRUE(f.is_open());
    const char extra = 0x5A;
    f.write(&extra, 1);
    f.close();
    verify_fallback_and_repair("unexpected file size");
  }

  // 9. Valid file for DUBIN copied onto REEDS_SHEPP filename (header key mismatch).
  {
    NodeHybrid::clearDistanceHeuristicMemoryCache();
    NodeHybrid::initMotionModel(MotionModel::DUBIN, sx, sy, bins, info);
    NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::DUBIN, bins, info);
    const DistanceHeuristicCacheKey dubin_key{dim, MotionModel::DUBIN, bins, 6.0f};
    const auto dubin_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
      tmp.path().string(), dubin_key);
    ASSERT_TRUE(std::filesystem::is_regular_file(dubin_file));
    std::filesystem::copy_file(
      dubin_file, cache_file, std::filesystem::copy_options::overwrite_existing);
    NodeHybrid::clearDistanceHeuristicMemoryCache();
    NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, info);
    verify_fallback_and_repair("header key mismatch");
  }

  // 10. Poisoned NaN entry with recomputed valid checksums must still be rejected.
  {
    rewriteValidCacheWithMutatedEntry(cache_file, 10u, std::numeric_limits<float>::quiet_NaN());
    verify_fallback_and_repair("non-finite or negative");
  }

  // 11. Poisoned +Inf entry with recomputed valid checksums must still be rejected.
  {
    rewriteValidCacheWithMutatedEntry(cache_file, 10u, std::numeric_limits<float>::infinity());
    verify_fallback_and_repair("non-finite or negative");
  }

  // 12. Poisoned negative entry with recomputed valid checksums must still be rejected.
  {
    rewriteValidCacheWithMutatedEntry(cache_file, 10u, -1.0f);
    verify_fallback_and_repair("non-finite or negative");
  }

#ifndef _WIN32
  // 13. Symlink at cache path pointing to a valid cache file must be rejected and replaced.
  {
    const auto target_copy = tmp.path() / "valid_target_copy.bin";
    std::filesystem::copy_file(
      cache_file, target_copy, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::remove(cache_file);
    std::filesystem::create_symlink(target_copy, cache_file);
    ASSERT_TRUE(std::filesystem::is_symlink(std::filesystem::symlink_status(cache_file)));
    verify_fallback_and_repair("symlink");
    EXPECT_FALSE(std::filesystem::is_symlink(std::filesystem::symlink_status(cache_file)));
    EXPECT_TRUE(std::filesystem::is_regular_file(std::filesystem::symlink_status(cache_file)));
  }
#endif
}

TEST(DistanceHeuristicCacheTest, unwritable_or_non_directory_cache_dir_degrades_gracefully)
{
  ScopedTempDir tmp("smac_dh_unwritable");
  const auto blocking_file = tmp.path() / "not_a_directory";
  {
    std::ofstream f(blocking_file);
    f << "regular file";
  }

  unsigned int sx = 100u;
  unsigned int sy = 100u;
  unsigned int bins = 36u;

  for (const auto & bad_dir : {blocking_file, blocking_file / "nested_child"}) {
    NodeHybrid::clearDistanceHeuristicMemoryCache();
    SearchInfo info;
    info.minimum_turning_radius = 6.0f;
    info.distance_heuristic_cache_dir = bad_dir.string();
    NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, info);
    EXPECT_NO_THROW(
      NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info));
    EXPECT_EQ(
      NodeHybrid::getLastDistanceHeuristicLoadSource(),
      NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
    EXPECT_GT(
      NodeHybrid::getDistanceHeuristic(
        NodeHybrid::Coordinates(53.0f, 52.0f, 4.0f),
        NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
        1.0f),
      0.0f);
  }

  // Transient write failure recovery: once the blocking file is removed, a subsequent
  // configure-time precompute persists the active RAM table without OMPL recomputation.
  std::filesystem::remove(blocking_file);
  SearchInfo recovery_info;
  recovery_info.minimum_turning_radius = 6.0f;
  recovery_info.distance_heuristic_cache_dir = blocking_file.string();
  NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, recovery_info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::MEMORY_ACTIVE);
  EXPECT_EQ(listFiles(blocking_file).size(), 1u);

#ifndef _WIN32
  {
    const auto ro_dir = tmp.path() / "readonly";
    std::filesystem::create_directories(ro_dir);
    ASSERT_EQ(::chmod(tmp.path().c_str(), 0755), 0);
    ASSERT_EQ(::chmod(ro_dir.c_str(), 0555), 0);

    // When running as root (e.g. inside Docker CI), temporarily drop effective UID to nobody
    // so the 0555 directory genuinely triggers EACCES on saveDistanceHeuristicCache.
    struct ScopedEuid
    {
      uid_t orig{0};
      bool dropped{false};
      ScopedEuid()
      : orig(::geteuid())
      {
        if (orig == 0) {
          dropped = (::seteuid(65534) == 0);
        }
      }
      ~ScopedEuid()
      {
        if (dropped) {
          const int rc = ::seteuid(orig);
          (void)rc;
        }
      }
    } euid_guard;

    if (::geteuid() != 0) {
      NodeHybrid::clearDistanceHeuristicMemoryCache();
      SearchInfo info;
      info.minimum_turning_radius = 6.0f;
      info.distance_heuristic_cache_dir = ro_dir.string();
      EXPECT_NO_THROW(
        NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info));
      EXPECT_EQ(
        NodeHybrid::getLastDistanceHeuristicLoadSource(),
        NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
      EXPECT_TRUE(listFiles(ro_dir).empty());

      const DistanceHeuristicCacheKey key{25.0f, MotionModel::REEDS_SHEPP, bins, 6.0f};
      std::string detail;
      EXPECT_FALSE(
        nav2_smac_planner::saveDistanceHeuristicCache(
          ro_dir.string(), key, NodeHybrid::dist_heuristic_lookup_table, detail));
      EXPECT_FALSE(detail.empty());
    }
    if (euid_guard.dropped) {
      ASSERT_EQ(::seteuid(euid_guard.orig), 0);
      euid_guard.dropped = false;
    }
    ::chmod(ro_dir.c_str(), 0755);
  }
#endif
}

TEST(DistanceHeuristicCacheTest, init_motion_model_key_change_never_touches_disk_cache)
{
  ScopedTempDir tmp("smac_dh_init_motion");
  const float dim = 25.0f;
  unsigned int sx = 100u;
  unsigned int sy = 100u;
  unsigned int bins = 36u;

  SearchInfo dubin_info;
  dubin_info.minimum_turning_radius = 6.0f;
  dubin_info.distance_heuristic_cache_dir = tmp.path().string();

  // Persist a DUBIN table on disk, then poison one entry with a valid sentinel.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  NodeHybrid::initMotionModel(MotionModel::DUBIN, sx, sy, bins, dubin_info);
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::DUBIN, bins, dubin_info);
  const NodeHybrid::Coordinates query(53.0f, 52.0f, 4.0f);
  const NodeHybrid::Coordinates goal(50.0f, 50.0f, 0.0f);
  const float baseline_dubin_h = NodeHybrid::getDistanceHeuristic(query, goal, 1.0f);

  const int floored = static_cast<int>(std::floor(dim / 2.0f));
  const int ceiling = static_cast<int>(std::ceil(dim / 2.0f));
  const size_t probe_idx = static_cast<size_t>(
    ((3 + floored) * ceiling * static_cast<int>(bins)) +
    (2 * static_cast<int>(bins)) + 4);
  ASSERT_FLOAT_EQ(NodeHybrid::dist_heuristic_lookup_table[probe_idx], baseline_dubin_h);

  const DistanceHeuristicCacheKey dubin_key{dim, MotionModel::DUBIN, bins, 6.0f};
  const auto dubin_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
    tmp.path().string(), dubin_key);
  const float sentinel_dubin_h = baseline_dubin_h + 0.375f;
  rewriteValidCacheWithMutatedEntry(dubin_file, probe_idx, sentinel_dubin_h);

  // Clear RAM and make REEDS_SHEPP active so DUBIN is NOT in RAM.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  SearchInfo rs_info;
  rs_info.minimum_turning_radius = 6.0f;
  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, rs_info);
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, rs_info);
  ASSERT_FALSE(NodeHybrid::dist_heuristic_lookup_table.empty());

  // initMotionModel with a differing key and cache_dir set must recompute in RAM without
  // reading the sentinel file from disk (fails immediately if allow_disk_cache flips to true).
  NodeHybrid::initMotionModel(MotionModel::DUBIN, sx, sy, bins, dubin_info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_FLOAT_EQ(NodeHybrid::getDistanceHeuristic(query, goal, 1.0f), baseline_dubin_h);
  EXPECT_NE(NodeHybrid::getDistanceHeuristic(query, goal, 1.0f), sentinel_dubin_h);

  // Also verify initMotionModel does not write to disk when the cache file is absent.
  std::filesystem::remove(dubin_file);
  ASSERT_TRUE(listFiles(tmp.path()).empty());
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, rs_info);
  NodeHybrid::precomputeDistanceHeuristic(dim, MotionModel::REEDS_SHEPP, bins, rs_info);
  NodeHybrid::initMotionModel(MotionModel::DUBIN, sx, sy, bins, dubin_info);
  EXPECT_EQ(
    NodeHybrid::getLastDistanceHeuristicLoadSource(),
    NodeHybrid::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_TRUE(listFiles(tmp.path()).empty());
}

TEST(DistanceHeuristicCacheTest, invalid_keys_and_bounds_are_rejected_cleanly)
{
  ScopedTempDir tmp("smac_dh_badkey");
  std::vector<float> out;
  std::string detail;

  // Even lookup_table_dim is rejected cleanly (Smac requires odd integer dims).
  const DistanceHeuristicCacheKey even_key{24.0f, MotionModel::REEDS_SHEPP, 36u, 6.0f};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(even_key), 0u);
  EXPECT_TRUE(
    nav2_smac_planner::distanceHeuristicCacheFilePath(tmp.path().string(), even_key).empty());
  EXPECT_EQ(
    nav2_smac_planner::loadDistanceHeuristicCache(
      tmp.path().string(), even_key, 100u, out, detail),
    DistanceHeuristicCacheStatus::INVALID);
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(tmp.path().string(), even_key, out, detail));

  // NaN / non-positive turning radius and invalid bins / overflow dims rejected cleanly.
  const DistanceHeuristicCacheKey nan_r{
    25.0f, MotionModel::REEDS_SHEPP, 36u, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(nan_r), 0u);
  const DistanceHeuristicCacheKey zero_r{25.0f, MotionModel::REEDS_SHEPP, 36u, 0.0f};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(zero_r), 0u);
  const DistanceHeuristicCacheKey zero_bins{25.0f, MotionModel::REEDS_SHEPP, 0u, 6.0f};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(zero_bins), 0u);
  const DistanceHeuristicCacheKey huge_bins{
    25.0f, MotionModel::REEDS_SHEPP,
    static_cast<unsigned int>(std::numeric_limits<int>::max()) + 1u, 6.0f};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(huge_bins), 0u);
  const DistanceHeuristicCacheKey overflow_key{
    16777215.0f, MotionModel::REEDS_SHEPP, 1000000u, 6.0f};
  EXPECT_EQ(nav2_smac_planner::distanceHeuristicExpectedEntryCount(overflow_key), 0u);
  EXPECT_TRUE(
    nav2_smac_planner::distanceHeuristicCacheFilePath(tmp.path().string(), overflow_key).empty());

  // saveDistanceHeuristicCache rejects wrong size, NaN, +Inf, and negative payloads.
  const DistanceHeuristicCacheKey valid_key{5.0f, MotionModel::REEDS_SHEPP, 8u, 2.0f};
  const size_t valid_count = nav2_smac_planner::distanceHeuristicExpectedEntryCount(valid_key);
  ASSERT_EQ(valid_count, 5u * 3u * 8u);
  std::vector<float> bad_size(valid_count - 1u, 1.0f);
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      tmp.path().string(), valid_key, bad_size, detail));
  std::vector<float> bad_payload(valid_count, 1.0f);
  bad_payload[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      tmp.path().string(), valid_key, bad_payload, detail));
  bad_payload[3] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      tmp.path().string(), valid_key, bad_payload, detail));
  bad_payload[3] = -0.25f;
  EXPECT_FALSE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      tmp.path().string(), valid_key, bad_payload, detail));
  EXPECT_TRUE(listFiles(tmp.path()).empty());

  // Direct invalid calls to precomputeDistanceHeuristic must throw without corrupting active table.
  NodeHybrid::clearDistanceHeuristicMemoryCache();
  SearchInfo info;
  info.minimum_turning_radius = 6.0f;
  unsigned int sx = 100u;
  unsigned int sy = 100u;
  unsigned int bins = 36u;
  NodeHybrid::initMotionModel(MotionModel::REEDS_SHEPP, sx, sy, bins, info);
  NodeHybrid::precomputeDistanceHeuristic(25.0f, MotionModel::REEDS_SHEPP, bins, info);
  const float expected_h = NodeHybrid::getDistanceHeuristic(
    NodeHybrid::Coordinates(53.0f, 52.0f, 4.0f),
    NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
    1.0f);
  const size_t prev_size = NodeHybrid::dist_heuristic_lookup_table.size();
  EXPECT_THROW(
    NodeHybrid::precomputeDistanceHeuristic(0.0f, MotionModel::REEDS_SHEPP, bins, info),
    std::invalid_argument);
  EXPECT_THROW(
    NodeHybrid::precomputeDistanceHeuristic(24.0f, MotionModel::REEDS_SHEPP, bins, info),
    std::invalid_argument);
  EXPECT_EQ(NodeHybrid::dist_heuristic_lookup_table.size(), prev_size);
  EXPECT_FLOAT_EQ(
    NodeHybrid::getDistanceHeuristic(
      NodeHybrid::Coordinates(53.0f, 52.0f, 4.0f),
      NodeHybrid::Coordinates(50.0f, 50.0f, 0.0f),
      1.0f),
    expected_h);
}

TEST(DistanceHeuristicCacheTest, concurrent_writers_and_readers_remain_valid)
{
  ScopedTempDir tmp("smac_dh_concurrent");
  const DistanceHeuristicCacheKey key{15.0f, MotionModel::REEDS_SHEPP, 36u, 5.0f};
  const size_t entries = nav2_smac_planner::distanceHeuristicExpectedEntryCount(key);
  ASSERT_GT(entries, 0u);

  std::vector<float> reference(entries);
  for (size_t i = 0u; i < entries; ++i) {
    reference[i] = static_cast<float>(i % 1024u) * 0.125f;
  }

  std::string seed_detail;
  ASSERT_TRUE(
    nav2_smac_planner::saveDistanceHeuristicCache(
      tmp.path().string(), key, reference, seed_detail)) << seed_detail;

  std::atomic<int> save_failures{0};
  std::atomic<int> load_corruptions{0};
  std::atomic<int> load_hits{0};
  std::atomic<int> writers_remaining{4};

  std::vector<std::thread> threads;
  for (int w = 0; w < 4; ++w) {
    threads.emplace_back(
      [&]() {
        for (int iter = 0; iter < 12; ++iter) {
          std::string detail;
          if (!nav2_smac_planner::saveDistanceHeuristicCache(
              tmp.path().string(), key, reference, detail))
          {
            save_failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
        writers_remaining.fetch_sub(1, std::memory_order_release);
      });
  }
  for (int r = 0; r < 4; ++r) {
    threads.emplace_back(
      [&]() {
        bool done_final_read = false;
        while (!done_final_read) {
          const bool all_written = writers_remaining.load(std::memory_order_acquire) == 0;
          std::vector<float> loaded;
          std::string detail;
          const auto status = nav2_smac_planner::loadDistanceHeuristicCache(
            tmp.path().string(), key, entries, loaded, detail);
          if (status == DistanceHeuristicCacheStatus::HIT) {
            load_hits.fetch_add(1, std::memory_order_relaxed);
            if (loaded.size() != reference.size() ||
            std::memcmp(
              loaded.data(), reference.data(), reference.size() * sizeof(float)) != 0)
            {
              load_corruptions.fetch_add(1, std::memory_order_relaxed);
            }
          } else {
            load_corruptions.fetch_add(1, std::memory_order_relaxed);
          }
          if (all_written) {
            done_final_read = true;
          }
        }
      });
  }
  for (auto & t : threads) {
    t.join();
  }

  EXPECT_EQ(save_failures.load(), 0);
  EXPECT_EQ(load_corruptions.load(), 0);
  EXPECT_GT(load_hits.load(), 0);
  EXPECT_EQ(listFiles(tmp.path()).size(), 1u)
    << "Concurrent atomic writers must leave only the final cache file and zero temp files";
}
