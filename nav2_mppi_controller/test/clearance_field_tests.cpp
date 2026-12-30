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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nav2_mppi_controller/tools/clearance_field.hpp"
#include "utils/costmap_fixture.hpp"

namespace
{
using mppi::ClearanceField;

uint32_t floatBits(float v)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::string fixturePath(const std::string & name)
{
  return std::string(MPPI_TEST_FIXTURE_DIR) + "/" + name;
}

geometry_msgs::msg::Point point(double x, double y)
{
  geometry_msgs::msg::Point p;
  p.x = x;
  p.y = y;
  return p;
}

// The live padded office footprint (rear-axle frame), as in the recorded dumps.
std::vector<geometry_msgs::msg::Point> liveFootprint()
{
  return {point(0.288, 0.147), point(0.288, -0.147), point(-0.062, -0.147), point(-0.062, 0.147)};
}

/// Lookup error statistics: lookup minus brute force, in metres and in cells.
struct ErrorStats
{
  double max_over{0.0};
  double max_over_cells{0.0};
  double max_under{0.0};
  size_t points{0};
  size_t above_tenth_mm{0};

  void add(float lookup, float brute, double resolution)
  {
    const double e = static_cast<double>(lookup) - static_cast<double>(brute);
    max_over = std::max(max_over, e);
    max_over_cells = std::max(max_over_cells, e / resolution);
    max_under = std::max(max_under, -e);
    above_tenth_mm += (e > 1.0e-4) ? 1u : 0u;
    ++points;
  }

  void print(const std::string & label) const
  {
    std::cout << label << " points=" << points
              << " max_overestimate_mm=" << max_over * 1000.0
              << " max_overestimate_cells=" << max_over_cells
              << " max_underestimate_mm=" << max_under * 1000.0
              << " over_0.1mm=" << above_tenth_mm << std::endl;
  }

  void check() const
  {
    EXPECT_LE(max_over_cells, ClearanceField::kLookupToleranceCells);
    // Never below the true clearance beyond float rounding.
    EXPECT_LE(max_under, 1.0e-5);
  }
};

/**
 * @brief Compare point lookups against brute force at random points near obstacles, and
 * outline minima (lookup, pruned and unpruned) against brute force at random poses
 */
void checkMap(
  const ClearanceField & field, const std::vector<geometry_msgs::msg::Point> & fp,
  double x0, double x1, double y0, double y1, size_t n_points, size_t n_poses,
  double resolution, std::mt19937 & rng, ErrorStats & points, ErrorStats & outlines,
  size_t & pruned_checks)
{
  std::uniform_real_distribution<double> ux(x0, x1), uy(y0, y1), uyaw(-M_PI, M_PI);
  for (size_t i = 0; i < n_points; ++i) {
    const double px = ux(rng), py = uy(rng);
    const float brute = field.bruteForcePointClearance(px, py);
    if (brute > 0.15f) {
      continue;  // Only the near-obstacle regime matters to the margin.
    }
    points.add(field.pointClearance(px, py), brute, resolution);
  }
  const float caps[] = {ClearanceField::kNoObstacle, 0.005f, 0.01f, 0.015f};
  for (size_t i = 0; i < n_poses; ++i) {
    const double px = ux(rng), py = uy(rng), yaw = uyaw(rng);
    const float brute = field.bruteForceOutlineClearance(fp, px, py, yaw,
        ClearanceField::kNoObstacle);
    if (brute > 0.10f) {
      continue;
    }
    const float unpruned = field.outlineClearance(fp, px, py, yaw, ClearanceField::kNoObstacle,
        false);
    outlines.add(unpruned, brute, resolution);
    for (const float cap : caps) {
      const float a = field.outlineClearance(fp, px, py, yaw, cap, false);
      const float b = field.outlineClearance(fp, px, py, yaw, cap, true);
      ASSERT_EQ(floatBits(a), floatBits(b)) << "pruned != unpruned at (" << px << ", " << py <<
        ", " << yaw << ") cap " << cap;
      ++pruned_checks;
    }
  }
}

TEST(ClearanceField, EmptyMapHasNoObstacle)
{
  std::vector<unsigned char> costs(40 * 30, 0);
  costs[5] = 253;
  ClearanceField field;
  ASSERT_TRUE(field.update(costs.data(), 40, 30, 0.02, 0.0, 0.0, true));
  EXPECT_TRUE(field.valid());
  EXPECT_FALSE(field.hasObstacles());
  EXPECT_EQ(field.pointClearance(0.3, 0.3), ClearanceField::kNoObstacle);
  EXPECT_EQ(field.outlineClearance(liveFootprint(), 0.4, 0.3, 0.0, 0.01f), 0.01f);
}

TEST(ClearanceField, SingleCellIsSquareNotCentre)
{
  std::vector<unsigned char> costs(50 * 50, 0);
  costs[25 * 50 + 25] = 254;  // Square [0.50, 0.52] x [0.50, 0.52].
  ClearanceField field;
  field.update(costs.data(), 50, 50, 0.02, 0.0, 0.0, true);
  EXPECT_NEAR(field.pointClearance(0.55, 0.51), 0.03, 1e-6);   // Facing the square: to the edge.
  EXPECT_NEAR(field.pointClearance(0.55, 0.55), std::hypot(0.03, 0.03), 1e-6);  // To the corner.
  EXPECT_NEAR(field.pointClearance(0.51, 0.51), 0.0, 1e-6);    // Inside.
}

TEST(ClearanceField, UnknownCountsOnlyWhenFlagged)
{
  std::vector<unsigned char> costs(50 * 50, 0);
  costs[25 * 50 + 25] = 255;
  costs[25 * 50 + 10] = 253;
  ClearanceField field;
  field.update(costs.data(), 50, 50, 0.02, 0.0, 0.0, false);
  EXPECT_FALSE(field.hasObstacles());
  EXPECT_TRUE(field.update(costs.data(), 50, 50, 0.02, 0.0, 0.0, true));
  EXPECT_TRUE(field.hasObstacles());
  EXPECT_NEAR(field.pointClearance(0.55, 0.51), 0.03, 1e-6);
}

TEST(ClearanceField, CacheKeyIsSizeResolutionOriginAndMask)
{
  std::vector<unsigned char> costs(60 * 40, 0);
  costs[10 * 60 + 30] = 254;
  ClearanceField field;
  EXPECT_TRUE(field.update(costs.data(), 60, 40, 0.02, 1.0, 2.0, false));
  EXPECT_EQ(field.buildCount(), 1u);
  // Non-obstacle cost changes do not change the mask.
  costs[11 * 60 + 30] = 253;
  costs[12 * 60 + 30] = 100;
  EXPECT_FALSE(field.update(costs.data(), 60, 40, 0.02, 1.0, 2.0, false));
  // A copy of the same map at another address is the same key.
  std::vector<unsigned char> copy = costs;
  EXPECT_FALSE(field.update(copy.data(), 60, 40, 0.02, 1.0, 2.0, false));
  EXPECT_EQ(field.buildCount(), 1u);
  // Origin move, resolution, size, obstacle change, and 255 under a changed flag all rebuild.
  EXPECT_TRUE(field.update(costs.data(), 60, 40, 0.02, 1.02, 2.0, false));
  EXPECT_TRUE(field.update(costs.data(), 60, 40, 0.05, 1.02, 2.0, false));
  EXPECT_TRUE(field.update(costs.data(), 40, 60, 0.05, 1.02, 2.0, false));
  costs[20 * 60 + 5] = 254;
  EXPECT_TRUE(field.update(costs.data(), 40, 60, 0.05, 1.02, 2.0, false));
  EXPECT_FALSE(field.update(costs.data(), 40, 60, 0.05, 1.02, 2.0, true));  // No 255 cells.
  costs[0] = 255;
  EXPECT_TRUE(field.update(costs.data(), 40, 60, 0.05, 1.02, 2.0, true));
  EXPECT_TRUE(field.update(costs.data(), 40, 60, 0.05, 1.02, 2.0, false));
  EXPECT_EQ(field.buildCount(), 7u);
  // Moved obstacle at an unchanged count rebuilds and answers for the new place.
  std::vector<unsigned char> a(30 * 30, 0), b(30 * 30, 0);
  a[15 * 30 + 3] = 254;
  b[15 * 30 + 26] = 254;
  ClearanceField moved;
  moved.update(a.data(), 30, 30, 0.02, 0.0, 0.0, false);
  const float before = moved.pointClearance(0.53, 0.31);
  EXPECT_TRUE(moved.update(b.data(), 30, 30, 0.02, 0.0, 0.0, false));
  EXPECT_LT(moved.pointClearance(0.53, 0.31), before);
}

TEST(ClearanceField, RandomGridsMatchBruteForce)
{
  std::mt19937 rng(20261230u);
  ErrorStats points[2], outlines[2];  // 0.02 m and 0.05 m grids
  size_t pruned_checks = 0;
  const auto fp = liveFootprint();
  for (int g = 0; g < 60; ++g) {
    std::uniform_int_distribution<int> side(20, 90);
    const unsigned int sx = side(rng), sy = side(rng);
    const double res = (g % 3 == 0) ? 0.05 : 0.02;
    const double ox = -1.0 + 0.37 * g, oy = 0.5 - 0.11 * g;
    std::vector<unsigned char> costs(static_cast<size_t>(sx) * sy, 0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double density = 0.002 + 0.15 * u(rng);
    for (auto & c : costs) {
      const double r = u(rng);
      c = (r < density) ? 254 : (r < density * 1.3 ? 255 : (r < 0.5 ? 253 : 0));
    }
    // Some walls and inside corners, the geometry that defeats a single nearest centre.
    std::uniform_int_distribution<unsigned int> wx(0, sx - 1), wy(0, sy - 1);
    for (int w = 0; w < 3; ++w) {
      const unsigned int cx = wx(rng), cy = wy(rng);
      for (unsigned int x = 0; x < sx; ++x) {
        costs[cy * sx + x] = 254;
      }
      for (unsigned int y = 0; y < sy; ++y) {
        costs[y * sx + cx] = 254;
      }
    }
    ClearanceField field;
    field.update(costs.data(), sx, sy, res, ox, oy, g % 2 == 0);
    ASSERT_TRUE(field.hasObstacles());
    const int r = (res == 0.02) ? 0 : 1;
    checkMap(
      field, fp, ox, ox + sx * res, oy, oy + sy * res, 3000, 150, res, rng, points[r],
      outlines[r], pruned_checks);
  }
  points[0].print("CLEARANCE_LOOKUP random_grids res=0.02 points");
  points[1].print("CLEARANCE_LOOKUP random_grids res=0.05 points");
  outlines[0].print("CLEARANCE_LOOKUP random_grids res=0.02 outlines");
  outlines[1].print("CLEARANCE_LOOKUP random_grids res=0.05 outlines");
  std::cout << "CLEARANCE_LOOKUP random_grids pruned_eq_unpruned_checks=" << pruned_checks <<
    std::endl;
  for (int r = 0; r < 2; ++r) {
    EXPECT_GT(points[r].points, 10000u);
    EXPECT_GT(outlines[r].points, 200u);
    points[r].check();
    outlines[r].check();
  }
}

class RecordedCostmap : public ::testing::TestWithParam<const char *> {};

TEST_P(RecordedCostmap, MatchesBruteForce)
{
  CostmapFixture fx;
  ASSERT_TRUE(loadCostmapFixture(fixturePath(GetParam()), fx)) << GetParam();
  ASSERT_EQ(fx.costs.size(), static_cast<size_t>(fx.size_x) * fx.size_y);
  std::mt19937 rng(7u);
  ErrorStats points, outlines;
  size_t pruned_checks = 0;
  for (const bool unknown_is_obstacle : {false, true}) {
    ClearanceField field;
    field.update(
      fx.costs.data(), fx.size_x, fx.size_y, fx.resolution, fx.origin_x, fx.origin_y,
      unknown_is_obstacle);
    ASSERT_TRUE(field.hasObstacles());
    // Whole map for points; poses within 0.6 m of the recorded robot pose.
    checkMap(
      field, fx.footprint, fx.origin_x, fx.origin_x + fx.size_x * fx.resolution,
      fx.origin_y, fx.origin_y + fx.size_y * fx.resolution, 40000, 0, fx.resolution, rng,
      points, outlines, pruned_checks);
    checkMap(
      field, fx.footprint, fx.pose_x - 0.6, fx.pose_x + 0.6, fx.pose_y - 0.6, fx.pose_y + 0.6,
      20000, 4000, fx.resolution, rng, points, outlines, pruned_checks);
  }
  const std::string label = std::string("CLEARANCE_LOOKUP fixture=") + GetParam();
  points.print(label + " points");
  outlines.print(label + " outlines");
  std::cout << label << " pruned_eq_unpruned_checks=" << pruned_checks << std::endl;
  EXPECT_GT(points.points, 10000u);
  EXPECT_GT(outlines.points, 500u);
  points.check();
  outlines.check();
}

INSTANTIATE_TEST_SUITE_P(
  SeCornerAndGate, RecordedCostmap,
  ::testing::Values("mppi_se_corner_costmap.txt", "mppi_gate_costmap.txt"));

}  // namespace

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
