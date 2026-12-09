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

#include "nav2_smac_planner/distance_heuristic_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <system_error>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#endif

#include "ompl/config.h"

namespace nav2_smac_planner
{

namespace
{

constexpr char kCacheMagic[8] = {'S', 'M', 'A', 'C', 'D', 'H', '0', '1'};
constexpr uint32_t kCacheFormatVersion = 1u;
constexpr uint32_t kCacheEndianTag = 0x01020304u;
constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1aPrime = 1099511628211ULL;
constexpr size_t kMaxIoChunk = 16u * 1024u * 1024u;

const std::array<uint32_t, 256> & crc32Table()
{
  static const std::array<uint32_t, 256> kTable = []() {
      std::array<uint32_t, 256> table{};
      for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
          c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        table[i] = c;
      }
      return table;
    }();
  return kTable;
}

std::string errnoMessage(int err)
{
  return std::system_category().message(err);
}

const char * hostEndianTag()
{
  const uint32_t tag = kCacheEndianTag;
  uint8_t first_byte = 0u;
  std::memcpy(&first_byte, &tag, sizeof(first_byte));
  return first_byte == 0x04u ? "le" : "be";
}

uint64_t nextTempNonce(uint64_t seq)
{
  const uint64_t now = static_cast<uint64_t>(
    std::chrono::steady_clock::now().time_since_epoch().count());
  uint64_t entropy = now ^ (seq * 0x9E3779B97F4A7C15ULL);
  try {
    std::random_device rd;
    const uint64_t hi = static_cast<uint64_t>(rd());
    const uint64_t lo = static_cast<uint64_t>(rd());
    entropy ^= (hi << 32u) | lo;
  } catch (...) {
    // Fall back to clock + sequence mixing if random_device is unavailable.
  }
  return entropy;
}

uint32_t canonicalFloatBits(float value)
{
  if (value == 0.0f) {
    value = 0.0f;  // Canonicalize -0.0f to +0.0f.
  }
  uint32_t bits = 0u;
  static_assert(sizeof(bits) == sizeof(value), "Expected 32-bit float");
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

uint32_t computeHeaderCrc32(const DistanceHeuristicCacheHeader & header)
{
  uint32_t crc32 = 0u;
  uint64_t fnv1a = 0u;
  computeDistanceHeuristicChecksums(
    &header,
    offsetof(DistanceHeuristicCacheHeader, header_crc32),
    crc32,
    fnv1a);
  return crc32;
}

bool isValidMotionModel(const MotionModel & model)
{
  return model == MotionModel::DUBIN || model == MotionModel::REEDS_SHEPP;
}

bool isValidCacheKey(const DistanceHeuristicCacheKey & key)
{
  if (!isValidMotionModel(key.motion_model)) {
    return false;
  }
  if (key.dim_3_size == 0u ||
    key.dim_3_size > static_cast<unsigned int>(std::numeric_limits<int>::max()))
  {
    return false;
  }
  if (!std::isfinite(key.lookup_table_dim) || key.lookup_table_dim < 1.0f) {
    return false;
  }
  // Exact odd integer within float32 exact integer range (2^24).
  if (key.lookup_table_dim > 16777215.0f ||
    std::floor(key.lookup_table_dim) != key.lookup_table_dim)
  {
    return false;
  }
  const uint64_t dim_u64 = static_cast<uint64_t>(key.lookup_table_dim);
  if ((dim_u64 % 2u) != 1u) {
    return false;
  }
  if (!std::isfinite(key.min_turning_radius) || key.min_turning_radius <= 0.0f) {
    return false;
  }
  return true;
}

DistanceHeuristicCacheHeader makeHeader(
  const DistanceHeuristicCacheKey & key,
  uint64_t entry_count,
  uint32_t payload_crc32,
  uint64_t payload_fnv1a)
{
  DistanceHeuristicCacheHeader header{};
  std::memcpy(header.magic, kCacheMagic, sizeof(kCacheMagic));
  header.format_version = kCacheFormatVersion;
  header.endian_tag = kCacheEndianTag;
  header.float_size = static_cast<uint32_t>(sizeof(float));
  header.ompl_version = distanceHeuristicCacheOmplVersion();
  header.motion_model = static_cast<uint32_t>(key.motion_model);
  header.dim_3_size = static_cast<uint32_t>(key.dim_3_size);
  header.lookup_table_dim_bits = canonicalFloatBits(key.lookup_table_dim);
  header.min_turning_radius_bits = canonicalFloatBits(key.min_turning_radius);
  header.entry_count = entry_count;
  header.payload_fnv1a = payload_fnv1a;
  header.payload_crc32 = payload_crc32;
  header.header_crc32 = computeHeaderCrc32(header);
  return header;
}

bool validateHeader(
  const DistanceHeuristicCacheHeader & header,
  const DistanceHeuristicCacheKey & key,
  size_t expected_entries,
  std::string & detail_out)
{
  if (std::memcmp(header.magic, kCacheMagic, sizeof(kCacheMagic)) != 0) {
    detail_out = "magic mismatch";
    return false;
  }
  if (header.endian_tag != kCacheEndianTag) {
    detail_out = "endianness mismatch";
    return false;
  }
  if (header.format_version != kCacheFormatVersion) {
    detail_out = "format version mismatch";
    return false;
  }
  if (header.float_size != static_cast<uint32_t>(sizeof(float))) {
    detail_out = "float size mismatch";
    return false;
  }
  if (header.header_crc32 != computeHeaderCrc32(header)) {
    detail_out = "header checksum mismatch";
    return false;
  }
  if (header.ompl_version != distanceHeuristicCacheOmplVersion() ||
    header.motion_model != static_cast<uint32_t>(key.motion_model) ||
    header.dim_3_size != static_cast<uint32_t>(key.dim_3_size) ||
    header.lookup_table_dim_bits != canonicalFloatBits(key.lookup_table_dim) ||
    header.min_turning_radius_bits != canonicalFloatBits(key.min_turning_radius) ||
    header.entry_count != static_cast<uint64_t>(expected_entries))
  {
    detail_out = "header key mismatch";
    return false;
  }
  return true;
}

bool validatePayload(
  const std::vector<float> & loaded,
  const DistanceHeuristicCacheHeader & header,
  std::string & detail_out)
{
  uint32_t actual_crc32 = 0u;
  uint64_t actual_fnv1a = 0u;
  computeDistanceHeuristicChecksums(
    loaded.data(), loaded.size() * sizeof(float), actual_crc32, actual_fnv1a);
  if (actual_crc32 != header.payload_crc32 || actual_fnv1a != header.payload_fnv1a) {
    detail_out = "payload checksum mismatch";
    return false;
  }
  for (const float value : loaded) {
    if (!std::isfinite(value) || value < 0.0f) {
      detail_out = "non-finite or negative entry in cache payload";
      return false;
    }
  }
  return true;
}

std::string buildTempSuffix(int64_t pid, uint64_t seq)
{
  std::ostringstream suffix;
  suffix.imbue(std::locale::classic());
  suffix << ".tmp." << pid << "." << seq << "."
         << std::hex << std::setw(16) << std::setfill('0') << nextTempNonce(seq);
  return suffix.str();
}

#ifndef _WIN32
struct ReadFdGuard
{
  int fd{-1};
  ~ReadFdGuard()
  {
    if (fd >= 0) {
      ::close(fd);
    }
  }
};

bool readAllFd(int fd, void * data, size_t byte_count, bool & eof_out, int & err_out)
{
  eof_out = false;
  err_out = 0;
  auto * bytes = static_cast<uint8_t *>(data);
  size_t remaining = byte_count;
  while (remaining > 0u) {
    const size_t chunk = remaining > kMaxIoChunk ? kMaxIoChunk : remaining;
    const ssize_t n = ::read(fd, bytes, chunk);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      err_out = errno;
      return false;
    }
    if (n == 0) {
      eof_out = true;
      return false;
    }
    bytes += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }
  return true;
}

bool writeAllFd(int fd, const void * data, size_t byte_count, int & err_out)
{
  err_out = 0;
  const auto * bytes = static_cast<const uint8_t *>(data);
  size_t remaining = byte_count;
  while (remaining > 0u) {
    const size_t chunk = remaining > kMaxIoChunk ? kMaxIoChunk : remaining;
    const ssize_t written = ::write(fd, bytes, chunk);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      err_out = errno;
      return false;
    }
    if (written == 0) {
      err_out = EIO;
      return false;
    }
    bytes += static_cast<size_t>(written);
    remaining -= static_cast<size_t>(written);
  }
  return true;
}

bool fsyncFd(int fd, int & err_out)
{
  err_out = 0;
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    // Virtualized/network mounts may return EINVAL/EROFS/ENOTSUP/EOPNOTSUPP on fsync.
    if (errno == EINVAL || errno == EROFS || errno == ENOTSUP || errno == EOPNOTSUPP) {
      return true;
    }
    err_out = errno;
    return false;
  }
  return true;
}
#else
bool writeAllWinFd(int fd, const void * data, size_t byte_count, int & err_out)
{
  err_out = 0;
  const auto * bytes = static_cast<const uint8_t *>(data);
  size_t remaining = byte_count;
  while (remaining > 0u) {
    const unsigned int chunk =
      remaining > kMaxIoChunk ? static_cast<unsigned int>(kMaxIoChunk) :
      static_cast<unsigned int>(remaining);
    const int written = ::_write(fd, bytes, chunk);
    if (written < 0) {
      err_out = errno;
      return false;
    }
    if (written == 0) {
      err_out = EIO;
      return false;
    }
    bytes += static_cast<size_t>(written);
    remaining -= static_cast<size_t>(written);
  }
  return true;
}
#endif

}  // namespace

uint32_t distanceHeuristicCacheOmplVersion()
{
#ifdef OMPL_VERSION_VALUE
  return static_cast<uint32_t>(OMPL_VERSION_VALUE);
#else
  return 0u;
#endif
}

void computeDistanceHeuristicChecksums(
  const void * data,
  size_t byte_count,
  uint32_t & crc32_out,
  uint64_t & fnv1a_out)
{
  const auto & table = crc32Table();
  uint32_t crc = 0xFFFFFFFFu;
  uint64_t fnv = kFnv1aOffsetBasis;
  const auto * bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0u; i < byte_count; ++i) {
    const uint8_t b = bytes[i];
    crc = table[(crc ^ b) & 0xFFu] ^ (crc >> 8u);
    fnv ^= static_cast<uint64_t>(b);
    fnv *= kFnv1aPrime;
  }
  crc32_out = crc ^ 0xFFFFFFFFu;
  fnv1a_out = fnv;
}

size_t distanceHeuristicExpectedEntryCount(const DistanceHeuristicCacheKey & key)
{
  if (!isValidCacheKey(key)) {
    return 0u;
  }
  const uint64_t dim_u64 = static_cast<uint64_t>(key.lookup_table_dim);
  const uint64_t half_y_u64 = (dim_u64 + 1u) / 2u;
  const uint64_t bins_u64 = static_cast<uint64_t>(key.dim_3_size);
  const uint64_t max_bytes = std::min<uint64_t>(
    std::min<uint64_t>(
      std::numeric_limits<uint64_t>::max(),
      static_cast<uint64_t>(std::numeric_limits<size_t>::max())),
    static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()));
  const uint64_t max_entries =
    (max_bytes - sizeof(DistanceHeuristicCacheHeader)) / sizeof(float);
  if (dim_u64 > max_entries / half_y_u64) {
    return 0u;
  }
  const uint64_t xy_u64 = dim_u64 * half_y_u64;
  if (xy_u64 > max_entries / bins_u64) {
    return 0u;
  }
  return static_cast<size_t>(xy_u64 * bins_u64);
}

std::filesystem::path distanceHeuristicCacheFilePath(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key)
{
  if (cache_dir.empty() || distanceHeuristicExpectedEntryCount(key) == 0u) {
    return {};
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << "dist_heuristic_v" << kCacheFormatVersion
      << "_" << hostEndianTag()
      << "_ompl" << distanceHeuristicCacheOmplVersion()
      << "_m" << static_cast<uint32_t>(key.motion_model)
      << "_dim" << std::hex << std::setw(8) << std::setfill('0')
      << canonicalFloatBits(key.lookup_table_dim)
      << "_bins" << std::dec << key.dim_3_size
      << "_r" << std::hex << std::setw(8) << std::setfill('0')
      << canonicalFloatBits(key.min_turning_radius)
      << ".bin";
  return std::filesystem::path(cache_dir) / oss.str();
}

namespace
{

DistanceHeuristicCacheStatus loadDistanceHeuristicCacheImpl(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  size_t expected_entries,
  std::vector<float> & table_out,
  std::string & detail_out)
{
  detail_out.clear();
  if (cache_dir.empty()) {
    detail_out = "cache directory empty";
    return DistanceHeuristicCacheStatus::MISS;
  }
  const size_t key_entries = distanceHeuristicExpectedEntryCount(key);
  if (key_entries == 0u || key_entries != expected_entries) {
    detail_out = "cache key invalid or entry count mismatch";
    return DistanceHeuristicCacheStatus::INVALID;
  }

  const std::filesystem::path path = distanceHeuristicCacheFilePath(cache_dir, key);
  if (path.empty()) {
    detail_out = "failed to build cache file path";
    return DistanceHeuristicCacheStatus::INVALID;
  }

  const uint64_t payload_bytes = static_cast<uint64_t>(expected_entries) * sizeof(float);
  const uint64_t expected_file_bytes = sizeof(DistanceHeuristicCacheHeader) + payload_bytes;

#ifndef _WIN32
  int fd = -1;
  do {
    fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) {
    if (errno == ENOENT) {
      detail_out = "cache file not found";
      return DistanceHeuristicCacheStatus::MISS;
    }
    if (errno == ELOOP) {
      detail_out = "cache path is a symlink";
      return DistanceHeuristicCacheStatus::INVALID;
    }
    detail_out = "open failed: " + errnoMessage(errno);
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
  ReadFdGuard fd_guard{fd};

  struct stat st {};
  if (::fstat(fd_guard.fd, &st) != 0) {
    detail_out = "fstat failed: " + errnoMessage(errno);
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
  if (!S_ISREG(st.st_mode)) {
    detail_out = "cache path is not a regular file";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected_file_bytes) {
    detail_out = "unexpected file size";
    return DistanceHeuristicCacheStatus::INVALID;
  }

  DistanceHeuristicCacheHeader header{};
  bool eof_hit = false;
  int read_err = 0;
  if (!readAllFd(fd_guard.fd, &header, sizeof(header), eof_hit, read_err)) {
    if (eof_hit) {
      detail_out = "short header read";
      return DistanceHeuristicCacheStatus::INVALID;
    }
    detail_out = "header read failed: " + errnoMessage(read_err);
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }

  if (!validateHeader(header, key, expected_entries, detail_out)) {
    return DistanceHeuristicCacheStatus::INVALID;
  }

  std::vector<float> loaded;
  try {
    loaded.resize(expected_entries);
  } catch (const std::bad_alloc &) {
    detail_out = "allocation failed while loading cache";
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }

  if (!readAllFd(
      fd_guard.fd, loaded.data(), static_cast<size_t>(payload_bytes), eof_hit, read_err))
  {
    if (eof_hit) {
      detail_out = "short payload read";
      return DistanceHeuristicCacheStatus::INVALID;
    }
    detail_out = "payload read failed: " + errnoMessage(read_err);
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }

  char extra = 0;
  ssize_t trailing = 0;
  do {
    trailing = ::read(fd_guard.fd, &extra, 1u);
  } while (trailing < 0 && errno == EINTR);
  if (trailing > 0) {
    detail_out = "trailing bytes after payload";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  if (trailing < 0) {
    detail_out = "trailing probe failed: " + errnoMessage(errno);
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
#else
  std::error_code ec;
  const std::filesystem::file_status st = std::filesystem::symlink_status(path, ec);
  if (ec) {
    if (ec == std::errc::no_such_file_or_directory) {
      detail_out = "cache file not found";
      return DistanceHeuristicCacheStatus::MISS;
    }
    detail_out = "stat failed: " + ec.message();
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
  if (!std::filesystem::exists(st)) {
    detail_out = "cache file not found";
    return DistanceHeuristicCacheStatus::MISS;
  }
  if (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
    detail_out = "cache path is not a regular file";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  const uint64_t actual_file_bytes = std::filesystem::file_size(path, ec);
  if (ec) {
    if (ec == std::errc::no_such_file_or_directory) {
      detail_out = "cache file not found";
      return DistanceHeuristicCacheStatus::MISS;
    }
    detail_out = "file_size failed: " + ec.message();
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
  if (actual_file_bytes != expected_file_bytes) {
    detail_out = "unexpected file size";
    return DistanceHeuristicCacheStatus::INVALID;
  }

  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    detail_out = "failed to open cache file for reading";
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }

  DistanceHeuristicCacheHeader header{};
  input.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!input || static_cast<size_t>(input.gcount()) != sizeof(header)) {
    detail_out = "short header read";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  if (!validateHeader(header, key, expected_entries, detail_out)) {
    return DistanceHeuristicCacheStatus::INVALID;
  }

  std::vector<float> loaded;
  try {
    loaded.resize(expected_entries);
  } catch (const std::bad_alloc &) {
    detail_out = "allocation failed while loading cache";
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }

  input.read(
    reinterpret_cast<char *>(loaded.data()),
    static_cast<std::streamsize>(payload_bytes));
  if (!input || static_cast<uint64_t>(input.gcount()) != payload_bytes) {
    detail_out = "short payload read";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  char extra = 0;
  if (input.read(&extra, 1)) {
    detail_out = "trailing bytes after payload";
    return DistanceHeuristicCacheStatus::INVALID;
  }
  if (input.bad() || !input.eof()) {
    detail_out = "failed verifying end of cache file";
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
#endif

  if (!validatePayload(loaded, header, detail_out)) {
    return DistanceHeuristicCacheStatus::INVALID;
  }

  table_out.swap(loaded);
  return DistanceHeuristicCacheStatus::HIT;
}

bool saveDistanceHeuristicCacheImpl(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  const std::vector<float> & table,
  std::string & detail_out)
{
  detail_out.clear();
  if (cache_dir.empty()) {
    detail_out = "cache directory empty";
    return false;
  }
  const size_t expected_entries = distanceHeuristicExpectedEntryCount(key);
  if (expected_entries == 0u || table.size() != expected_entries) {
    detail_out = "table size does not match cache key";
    return false;
  }
  for (const float value : table) {
    if (!std::isfinite(value) || value < 0.0f) {
      detail_out = "refusing to cache non-finite or negative entry";
      return false;
    }
  }

  const std::filesystem::path dir_path(cache_dir);
  std::error_code ec;
  if (std::filesystem::exists(dir_path, ec)) {
    if (!std::filesystem::is_directory(dir_path, ec)) {
      detail_out = "cache_dir exists and is not a directory";
      return false;
    }
  } else {
    ec.clear();
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
      detail_out = "failed to create cache directory: " + ec.message();
      return false;
    }
    if (!std::filesystem::is_directory(dir_path, ec)) {
      detail_out = "cache_dir is not a directory after creation";
      return false;
    }
  }

  const std::filesystem::path final_path = distanceHeuristicCacheFilePath(cache_dir, key);
  if (final_path.empty()) {
    detail_out = "failed to build cache file path";
    return false;
  }

  const size_t payload_bytes = table.size() * sizeof(float);
  uint32_t payload_crc32 = 0u;
  uint64_t payload_fnv1a = 0u;
  computeDistanceHeuristicChecksums(table.data(), payload_bytes, payload_crc32, payload_fnv1a);
  const DistanceHeuristicCacheHeader header = makeHeader(
    key, static_cast<uint64_t>(table.size()), payload_crc32, payload_fnv1a);

  static std::atomic<uint64_t> tmp_counter{0u};

#ifndef _WIN32
  int fd = -1;
  std::filesystem::path tmp_path;
  const int64_t pid = static_cast<int64_t>(::getpid());
  for (int attempt = 0; attempt < 16; ++attempt) {
    const uint64_t seq = tmp_counter.fetch_add(1u, std::memory_order_relaxed);
    tmp_path = final_path;
    tmp_path += buildTempSuffix(pid, seq);
    do {
      fd = ::open(
        tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd >= 0) {
      break;
    }
    if (errno != EEXIST) {
      detail_out = "failed to create temp cache file: " + errnoMessage(errno);
      return false;
    }
  }
  if (fd < 0) {
    detail_out = "failed to allocate unique temp cache filename";
    return false;
  }

  struct TempFileGuard
  {
    int fd{-1};
    std::filesystem::path path;
    bool keep{false};
    ~TempFileGuard()
    {
      if (fd >= 0) {
        ::close(fd);
      }
      if (!keep && !path.empty()) {
        ::unlink(path.c_str());
      }
    }
  } guard{fd, std::move(tmp_path), false};

  int io_err = 0;
  if (!writeAllFd(guard.fd, &header, sizeof(header), io_err) ||
    !writeAllFd(guard.fd, table.data(), payload_bytes, io_err))
  {
    detail_out = "write failed: " + errnoMessage(io_err);
    return false;
  }
  if (!fsyncFd(guard.fd, io_err)) {
    detail_out = "fsync failed: " + errnoMessage(io_err);
    return false;
  }
  const int close_rc = ::close(guard.fd);
  guard.fd = -1;
  if (close_rc != 0) {
    detail_out = "close failed: " + errnoMessage(errno);
    return false;
  }
  if (std::rename(guard.path.c_str(), final_path.c_str()) != 0) {
    detail_out = "atomic rename failed: " + errnoMessage(errno);
    return false;
  }
  guard.keep = true;

  // Best-effort directory fsync so the renamed entry survives sudden power loss.
  int dir_fd = -1;
  do {
    dir_fd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  } while (dir_fd < 0 && errno == EINTR);
  if (dir_fd >= 0) {
    int ignored_err = 0;
    (void)fsyncFd(dir_fd, ignored_err);
    ::close(dir_fd);
  }
  return true;
#else
  int fd = -1;
  std::filesystem::path tmp_path;
  const int64_t pid = static_cast<int64_t>(::_getpid());
  for (int attempt = 0; attempt < 16; ++attempt) {
    const uint64_t seq = tmp_counter.fetch_add(1u, std::memory_order_relaxed);
    tmp_path = final_path;
    tmp_path += buildTempSuffix(pid, seq);
    fd = ::_wopen(
      tmp_path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd >= 0) {
      break;
    }
    if (errno != EEXIST) {
      detail_out = "failed to create temp cache file: " + errnoMessage(errno);
      return false;
    }
  }
  if (fd < 0) {
    detail_out = "failed to allocate unique temp cache filename";
    return false;
  }

  struct WinTempFileGuard
  {
    int fd{-1};
    std::filesystem::path path;
    bool keep{false};
    ~WinTempFileGuard()
    {
      if (fd >= 0) {
        ::_close(fd);
      }
      if (!keep && !path.empty()) {
        std::error_code remove_ec;
        std::filesystem::remove(path, remove_ec);
      }
    }
  } guard{fd, std::move(tmp_path), false};

  int io_err = 0;
  if (!writeAllWinFd(guard.fd, &header, sizeof(header), io_err) ||
    !writeAllWinFd(guard.fd, table.data(), payload_bytes, io_err))
  {
    detail_out = "write failed: " + errnoMessage(io_err);
    return false;
  }
  if (::_commit(guard.fd) != 0) {
    detail_out = "commit failed: " + errnoMessage(errno);
    return false;
  }
  const int close_rc = ::_close(guard.fd);
  guard.fd = -1;
  if (close_rc != 0) {
    detail_out = "close failed: " + errnoMessage(errno);
    return false;
  }
  std::error_code rename_ec;
  std::filesystem::rename(guard.path, final_path, rename_ec);
  if (rename_ec) {
    detail_out = "rename failed: " + rename_ec.message();
    return false;
  }
  guard.keep = true;
  return true;
#endif
}

}  // namespace

DistanceHeuristicCacheStatus loadDistanceHeuristicCache(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  size_t expected_entries,
  std::vector<float> & table_out,
  std::string & detail_out)
{
  try {
    return loadDistanceHeuristicCacheImpl(
      cache_dir, key, expected_entries, table_out, detail_out);
  } catch (const std::exception & e) {
    try {
      detail_out = std::string("unexpected exception while loading cache: ") + e.what();
    } catch (...) {
      detail_out.clear();
    }
    return DistanceHeuristicCacheStatus::IO_ERROR;
  } catch (...) {
    detail_out.clear();
    return DistanceHeuristicCacheStatus::IO_ERROR;
  }
}

bool saveDistanceHeuristicCache(
  const std::string & cache_dir,
  const DistanceHeuristicCacheKey & key,
  const std::vector<float> & table,
  std::string & detail_out)
{
  try {
    return saveDistanceHeuristicCacheImpl(cache_dir, key, table, detail_out);
  } catch (const std::exception & e) {
    try {
      detail_out = std::string("unexpected exception while saving cache: ") + e.what();
    } catch (...) {
      detail_out.clear();
    }
    return false;
  } catch (...) {
    detail_out.clear();
    return false;
  }
}

}  // namespace nav2_smac_planner
