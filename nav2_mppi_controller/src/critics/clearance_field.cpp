// Copyright (c) 2026 kaidokert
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

#include "nav2_mppi_controller/tools/clearance_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace mppi
{

namespace
{
constexpr unsigned char kLethal = 254;
constexpr unsigned char kNoInformation = 255;
// Largest map side the int16 feature coordinates can hold.
constexpr unsigned int kMaxSide = 32767u;
// Envelope bounds; finite on purpose (the package builds with -ffast-math).
constexpr double kEnvelopeBound = 1.0e30;
// Floating-point slack (m) added to the Lipschitz pruning bounds. It covers float rounding of
// the computed distances, far below lookupTolerance().
constexpr double kPruneSlack = 1.0e-5;
// Most footprint vertices kept on the stack; larger polygons use the heap.
constexpr size_t kStackVertices = 32u;

/**
 * @brief Exact distance from a point (cell units) to the square of cell (fx, fy), in cells
 */
inline float squareDistanceCells(double cx, double cy, int fx, int fy)
{
  const float dx = std::max(
    static_cast<float>(std::fabs(cx - (static_cast<double>(fx) + 0.5))) - 0.5f, 0.0f);
  const float dy = std::max(
    static_cast<float>(std::fabs(cy - (static_cast<double>(fy) + 0.5))) - 0.5f, 0.0f);
  return dx * dx + dy * dy;
}
}  // namespace

void ClearanceField::reset()
{
  valid_ = false;
  has_obstacles_ = false;
  size_x_ = 0u;
  size_y_ = 0u;
  mask_.clear();
  feature_x_.clear();
  feature_y_.clear();
  obstacle_cells_.clear();
}

bool ClearanceField::update(
  const unsigned char * costs, unsigned int size_x, unsigned int size_y,
  double resolution, double origin_x, double origin_y, bool unknown_is_obstacle)
{
  if (costs == nullptr || size_x == 0u || size_y == 0u || resolution <= 0.0 ||
    size_x > kMaxSide || size_y > kMaxSide)
  {
    reset();
    return false;
  }

  const size_t cells = static_cast<size_t>(size_x) * static_cast<size_t>(size_y);
  std::vector<uint8_t> mask(cells);
  for (size_t i = 0; i < cells; ++i) {
    const unsigned char c = costs[i];
    mask[i] = static_cast<uint8_t>(c == kLethal || (unknown_is_obstacle && c == kNoInformation));
  }

  if (valid_ && size_x == size_x_ && size_y == size_y_ && resolution == resolution_ &&
    origin_x == origin_x_ && origin_y == origin_y_ && mask == mask_)
  {
    return false;
  }

  size_x_ = size_x;
  size_y_ = size_y;
  resolution_ = resolution;
  origin_x_ = origin_x;
  origin_y_ = origin_y;
  mask_.swap(mask);
  build();
  valid_ = true;
  ++build_count_;
  return true;
}

void ClearanceField::build()
{
  const size_t sx = size_x_;
  const size_t sy = size_y_;
  const size_t cells = sx * sy;
  feature_x_.assign(cells, static_cast<int16_t>(-1));
  feature_y_.assign(cells, static_cast<int16_t>(-1));
  obstacle_cells_.clear();
  for (size_t i = 0; i < cells; ++i) {
    if (mask_[i]) {
      obstacle_cells_.push_back(static_cast<uint32_t>(i));
    }
  }
  has_obstacles_ = !obstacle_cells_.empty();
  if (!has_obstacles_) {
    return;
  }

  // Pass 1, columns: the nearest obstacle row in the same column (-1 if none).
  std::vector<int32_t> col_row(cells, -1);
  for (size_t x = 0; x < sx; ++x) {
    int32_t last = -1;
    for (size_t y = 0; y < sy; ++y) {
      if (mask_[y * sx + x]) {
        last = static_cast<int32_t>(y);
      }
      col_row[y * sx + x] = last;
    }
    int32_t next = -1;
    for (size_t yy = sy; yy-- > 0; ) {
      if (mask_[yy * sx + x]) {
        next = static_cast<int32_t>(yy);
      }
      const int32_t up = col_row[yy * sx + x];
      if (next >= 0 &&
        (up < 0 || next - static_cast<int32_t>(yy) < static_cast<int32_t>(yy) - up))
      {
        col_row[yy * sx + x] = next;
      }
    }
  }

  // Pass 2, rows: lower envelope of the parabolas (x - q)^2 + dy(q)^2 over columns q
  // (Felzenszwalb and Huttenlocher, "Distance Transforms of Sampled Functions", 2012),
  // carrying the site, so every cell gets its exactly nearest obstacle centre.
  std::vector<int32_t> v(sx);
  std::vector<double> z(sx + 1u);
  std::vector<double> f(sx);
  for (size_t y = 0; y < sy; ++y) {
    const int32_t * const row = col_row.data() + y * sx;
    int k = -1;
    for (size_t q = 0; q < sx; ++q) {
      if (row[q] < 0) {
        continue;
      }
      const double dy = static_cast<double>(row[q]) - static_cast<double>(y);
      const double qd = static_cast<double>(q);
      f[q] = dy * dy;
      double s = -kEnvelopeBound;
      while (k >= 0) {
        const double vk = static_cast<double>(v[k]);
        s = ((f[q] + qd * qd) - (f[v[k]] + vk * vk)) / (2.0 * qd - 2.0 * vk);
        if (s <= z[k]) {
          --k;
        } else {
          break;
        }
      }
      ++k;
      v[k] = static_cast<int32_t>(q);
      z[k] = (k == 0) ? -kEnvelopeBound : s;
      z[k + 1] = kEnvelopeBound;
    }
    if (k < 0) {
      continue;  // Unreachable while the map has an obstacle: every column pass then reached it.
    }
    int j = 0;
    for (size_t x = 0; x < sx; ++x) {
      const double xd = static_cast<double>(x);
      while (z[j + 1] < xd) {
        ++j;
      }
      const int32_t site = v[j];
      feature_x_[y * sx + x] = static_cast<int16_t>(site);
      feature_y_[y * sx + x] = static_cast<int16_t>(row[site]);
    }
  }
}

float ClearanceField::pointClearance(double x, double y) const
{
  if (!valid_ || !has_obstacles_) {
    return kNoObstacle;
  }
  const double cx = (x - origin_x_) / resolution_;
  const double cy = (y - origin_y_) / resolution_;
  const int max_x = static_cast<int>(size_x_) - 1;
  const int max_y = static_cast<int>(size_y_) - 1;
  const int ix = std::clamp(static_cast<int>(std::floor(cx)), 0, max_x);
  const int iy = std::clamp(static_cast<int>(std::floor(cy)), 0, max_y);
  float best = kNoObstacle;
  for (int yy = std::max(iy - 1, 0); yy <= std::min(iy + 1, max_y); ++yy) {
    const size_t row = static_cast<size_t>(yy) * size_x_;
    for (int xx = std::max(ix - 1, 0); xx <= std::min(ix + 1, max_x); ++xx) {
      const size_t idx = row + static_cast<size_t>(xx);
      const int fx = feature_x_[idx];
      if (fx < 0) {
        continue;
      }
      best = std::min(best, squareDistanceCells(cx, cy, fx, feature_y_[idx]));
    }
  }
  return std::sqrt(best) * static_cast<float>(resolution_);
}

float ClearanceField::bruteForcePointClearance(double x, double y) const
{
  if (!valid_ || !has_obstacles_) {
    return kNoObstacle;
  }
  const double cx = (x - origin_x_) / resolution_;
  const double cy = (y - origin_y_) / resolution_;
  double best = 1.0e30;
  for (const uint32_t i : obstacle_cells_) {
    const double fx = static_cast<double>(i % size_x_);
    const double fy = static_cast<double>(i / size_x_);
    const double dx = std::max(std::fabs(cx - (fx + 0.5)) - 0.5, 0.0);
    const double dy = std::max(std::fabs(cy - (fy + 0.5)) - 0.5, 0.0);
    best = std::min(best, dx * dx + dy * dy);
  }
  return static_cast<float>(std::sqrt(best) * resolution_);
}

template<typename PointFn>
float ClearanceField::outlineMin(
  const std::vector<geometry_msgs::msg::Point> & footprint,
  double x, double y, double yaw, float cap, bool prune, PointFn && point_fn) const
{
  const size_t n = footprint.size();
  if (n == 0u || !valid_ || !has_obstacles_) {
    return std::min(cap, kNoObstacle);
  }
  std::array<double, kStackVertices> vx_stack, vy_stack;
  std::array<float, kStackVertices> val_stack;
  std::vector<double> vx_heap, vy_heap;
  std::vector<float> val_heap;
  double * vx = vx_stack.data();
  double * vy = vy_stack.data();
  float * val = val_stack.data();
  if (n > kStackVertices) {
    vx_heap.resize(n);
    vy_heap.resize(n);
    val_heap.resize(n);
    vx = vx_heap.data();
    vy = vy_heap.data();
    val = val_heap.data();
  }

  // Same placement as ObstaclesCritic::costAtPose.
  const double cos_th = std::cos(yaw);
  const double sin_th = std::sin(yaw);
  float best = cap;
  for (size_t k = 0; k < n; ++k) {
    vx[k] = x + (footprint[k].x * cos_th - footprint[k].y * sin_th);
    vy[k] = y + (footprint[k].x * sin_th + footprint[k].y * cos_th);
    val[k] = point_fn(vx[k], vy[k]);
    best = std::min(best, val[k]);
  }

  const double step = 0.5 * resolution_;
  const double tol = static_cast<double>(lookupTolerance()) + kPruneSlack;
  for (size_t k = 0; k < n; ++k) {
    const size_t k1 = (k + 1u) % n;
    const double ex = vx[k1] - vx[k];
    const double ey = vy[k1] - vy[k];
    const double len = std::sqrt(ex * ex + ey * ey);
    const size_t m = std::max<size_t>(1u, static_cast<size_t>(std::ceil(len / step - 1.0e-9)));
    if (m == 1u) {
      continue;  // Both samples are vertices.
    }
    if (prune &&
      0.5 * (static_cast<double>(val[k]) + static_cast<double>(val[k1]) - len) - tol >=
      static_cast<double>(best))
    {
      continue;
    }
    const double spacing = len / static_cast<double>(m);
    size_t i = 1u;
    while (i < m) {
      const double t = static_cast<double>(i) / static_cast<double>(m);
      const float d = point_fn(vx[k] + t * ex, vy[k] + t * ey);
      if (d < best) {
        best = d;
      }
      size_t advance = 1u;
      if (prune) {
        // Samples within r of this one cannot go below best (1-Lipschitz, lookup error <= tol).
        const double r = static_cast<double>(d) - tol - static_cast<double>(best);
        if (r >= spacing) {
          advance += static_cast<size_t>(std::floor(r / spacing));
        }
      }
      i += advance;
    }
  }
  return best;
}

float ClearanceField::outlineClearance(
  const std::vector<geometry_msgs::msg::Point> & footprint,
  double x, double y, double yaw, float cap, bool prune) const
{
  return outlineMin(
    footprint, x, y, yaw, cap, prune, [this](double px, double py) {
      ++lookup_count_;
      return pointClearance(px, py);
    });
}

float ClearanceField::bruteForceOutlineClearance(
  const std::vector<geometry_msgs::msg::Point> & footprint,
  double x, double y, double yaw, float cap) const
{
  return outlineMin(
    footprint, x, y, yaw, cap, false, [this](double px, double py) {
      return bruteForcePointClearance(px, py);
    });
}

}  // namespace mppi
