// Copyright (c) 2026, Kaido Kert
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

// Tests of the footprint outline clearance cost (footprint_clearance_cost, default off):
// the node cost of a valid pose becomes max(pose cell cost, outline cost), where the
// outline cost is the inflation layer's curve applied to the clearance of the padded
// footprint outline, read bilinearly from an exact distance field of the searched costmap.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/inflation_layer.hpp"
#include "nav2_smac_planner/a_star.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/utils.hpp"
#include "nav2_util/lifecycle_node.hpp"

using nav2_costmap_2d::FREE_SPACE;
using nav2_costmap_2d::LETHAL_OBSTACLE;
using nav2_costmap_2d::NO_INFORMATION;

class RclCppFixture
{
public:
  RclCppFixture() {rclcpp::init(0, nullptr);}
  ~RclCppFixture() {rclcpp::shutdown();}
};
RclCppFixture g_rclcppfixture;

namespace
{

constexpr unsigned int kBins = 72;
constexpr double kResolution = 0.02;
// The office robot's footprint about the rear axle, with the global costmap's padding and
// its inflation layer's radius and scaling factor: inscribed radius 0.07 m, circumscribed
// 0.342 m, cutoff 0.38 - 0.07 = 0.31 m
const char kFootprint[] = "[[0.276,0.151],[0.276,-0.151],[-0.050,-0.151],[-0.050,0.151]]";
constexpr double kPadding = 0.02;
constexpr double kInflationRadius = 0.38;
constexpr double kCostScaling = 2.5;

std::shared_ptr<nav2_costmap_2d::Costmap2DROS> inflatedCostmap(
  const std::string & name, unsigned int size_x = 100, unsigned int size_y = 100)
{
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(name, "", name, true);
  costmap_ros->set_parameter(
    rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap_ros->declare_parameter(
    "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", kInflationRadius);
  costmap_ros->declare_parameter("inflation_layer.cost_scaling_factor", kCostScaling);
  costmap_ros->set_parameter(rclcpp::Parameter("footprint", std::string(kFootprint)));
  costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", kPadding));
  EXPECT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    nav2_util::CallbackReturn::SUCCESS);
  costmap_ros->pause();
  costmap_ros->getLayeredCostmap()->resizeMap(size_x, size_y, kResolution, 0.0, 0.0);
  return costmap_ros;
}

using Cells = std::vector<std::pair<unsigned int, unsigned int>>;

// Lethal cells and, optionally, their inflation written the way the inflation layer writes
// it (by the distance between cell centres); every other cell free
void paint(
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros, const Cells & lethal,
  const bool inflate)
{
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  auto costmap = costmap_ros->getCostmap();
  for (unsigned int x = 0; x != costmap->getSizeInCellsX(); x++) {
    for (unsigned int y = 0; y != costmap->getSizeInCellsY(); y++) {
      double cells = std::numeric_limits<double>::infinity();
      for (const auto & c : lethal) {
        cells = std::min(
          cells, std::hypot(static_cast<double>(x) - c.first, static_cast<double>(y) - c.second));
      }
      unsigned char cost = FREE_SPACE;
      if (cells == 0.0) {
        cost = LETHAL_OBSTACLE;
      } else if (inflate && cells * costmap->getResolution() <= inflation->getInflationRadius()) {
        cost = inflation->computeCost(cells);
      }
      costmap->setCost(x, y, cost);
    }
  }
}

Cells column(unsigned int x, unsigned int y0, unsigned int y1)
{
  Cells cells;
  for (unsigned int y = y0; y <= y1; y++) {
    cells.emplace_back(x, y);
  }
  return cells;
}

Cells row(unsigned int y, unsigned int x0, unsigned int x1)
{
  Cells cells;
  for (unsigned int x = x0; x <= x1; x++) {
    cells.emplace_back(x, y);
  }
  return cells;
}

// The inflation layer's curve on the outline clearance d (metres), cut off at the inflation
// radius minus the inscribed radius
double formula(std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros, double d)
{
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  const double cutoff =
    inflation->getInflationRadius() - costmap_ros->getLayeredCostmap()->getInscribedRadius();
  if (d > cutoff) {
    return 0.0;
  }
  return nav2_costmap_2d::MAX_NON_OBSTACLE * std::exp(-inflation->getCostScalingFactor() * d);
}

// One bilinear quantum: a quarter cell of clearance, expressed in cost at clearance d
double costTolerance(std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros, double d)
{
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  return formula(costmap_ros, d) * inflation->getCostScalingFactor() * 0.25 * kResolution;
}

nav2_smac_planner::GridCollisionChecker makeChecker(
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
  rclcpp_lifecycle::LifecycleNode::SharedPtr node, bool enabled, bool traverse_unknown = true)
{
  nav2_smac_planner::GridCollisionChecker checker(costmap_ros, kBins, node);
  checker.setFootprint(costmap_ros->getRobotFootprint(), false, 0.0);
  checker.setFootprintClearanceCost(enabled);
  checker.prepareFootprintClearanceCost(traverse_unknown);
  return checker;
}

// Brute force: the smallest distance from a densely sampled padded outline at a pose
// (continuous cells, heading in radians) to any lethal cell's square (its edge), in metres
double bruteOutlineClearance(
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros, const Cells & lethal,
  double x, double y, double theta)
{
  const auto footprint = costmap_ros->getRobotFootprint();
  double best = std::numeric_limits<double>::infinity();
  const double c = std::cos(theta), s = std::sin(theta);
  for (size_t i = 0; i != footprint.size(); i++) {
    const auto & a = footprint[i];
    const auto & b = footprint[(i + 1) % footprint.size()];
    const int steps = 40;
    for (int k = 0; k != steps; k++) {
      const double t = static_cast<double>(k) / steps;
      const double px = a.x + t * (b.x - a.x), py = a.y + t * (b.y - a.y);
      const double wx = x * kResolution + px * c - py * s;
      const double wy = y * kResolution + px * s + py * c;
      for (const auto & cell : lethal) {
        const double lo_x = cell.first * kResolution, lo_y = cell.second * kResolution;
        const double dx = std::max({lo_x - wx, 0.0, wx - (lo_x + kResolution)});
        const double dy = std::max({lo_y - wy, 0.0, wy - (lo_y + kResolution)});
        best = std::min(best, std::hypot(dx, dy));
      }
    }
  }
  return best;
}

}  // namespace

// (a) The outline cost against the formula on a known wall, at a front corner, a side
// midpoint and the rear edge, within one bilinear quantum (a quarter cell of clearance)
TEST(FootprintClearanceCost, outline_cost_matches_the_formula_at_corner_side_and_rear)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_formula");
  auto costmap_ros = inflatedCostmap("clearance_formula_map");
  const auto footprint = costmap_ros->getRobotFootprint();
  ASSERT_NEAR(costmap_ros->getLayeredCostmap()->getInscribedRadius(), 0.07, 1e-9);

  // Front corner: a wall across the map ahead, the robot turned 20 degrees (bin 4). The
  // nearest outline point is the front-right corner.
  {
    const Cells wall = column(52, 0, 99);
    paint(costmap_ros, wall, false);
    auto checker = makeChecker(costmap_ros, node, true);
    ASSERT_TRUE(checker.footprintClearanceCostActive());
    const float px = 30.25f, py = 50.0f, bin = 4.0f;
    const double theta = checker.getPrecomputedAngles()[4];
    double reach = -std::numeric_limits<double>::infinity();
    size_t nearest = 0;
    for (size_t i = 0; i != footprint.size(); i++) {
      const double rx = footprint[i].x * std::cos(theta) - footprint[i].y * std::sin(theta);
      if (rx > reach) {
        reach = rx;
        nearest = i;
      }
    }
    ASSERT_GT(footprint[nearest].x, 0.0);  // front
    ASSERT_LT(footprint[nearest].y, 0.0);  // right
    const double d = 52 * kResolution - (px * kResolution + reach);
    ASSERT_GT(d, 0.0);
    EXPECT_NEAR(checker.getOutlineClearance(px, py, bin), d, 0.25 * kResolution);
    EXPECT_FALSE(checker.inCollision(px, py, bin, true));
    EXPECT_FLOAT_EQ(static_cast<float>(costmap_ros->getCostmap()->getCost(30, 50)), 0.0f);
    EXPECT_GT(checker.getCost(), 0.0f);
    EXPECT_NEAR(checker.getCost(), formula(costmap_ros, d), costTolerance(costmap_ros, d));
  }

  // Side midpoint: a five-cell wall segment beside the middle of the left side, heading 0
  {
    // The padded left side runs from x = -0.07 to 0.296 m at y = 0.171 m: its middle is
    // 0.113 m ahead of the axle, 5.65 cells from 30.5
    const Cells wall = row(44, 34, 38);
    paint(costmap_ros, wall, false);
    auto checker = makeChecker(costmap_ros, node, true);
    const float px = 30.5f, py = 30.5f, bin = 0.0f;
    const double side_y = py * kResolution + 0.151 + kPadding;
    const double d = 44 * kResolution - side_y;
    EXPECT_NEAR(checker.getOutlineClearance(px, py, bin), d, 0.25 * kResolution);
    EXPECT_NEAR(
      checker.getOutlineClearance(px, py, bin),
      bruteOutlineClearance(costmap_ros, wall, px, py, 0.0), 0.25 * kResolution);
    EXPECT_FALSE(checker.inCollision(px, py, bin, true));
    EXPECT_NEAR(checker.getCost(), formula(costmap_ros, d), costTolerance(costmap_ros, d));
  }

  // Rear edge: a wall across the map behind, heading 0
  {
    const Cells wall = column(51, 0, 99);
    paint(costmap_ros, wall, false);
    auto checker = makeChecker(costmap_ros, node, true);
    const float px = 60.5f, py = 50.5f, bin = 0.0f;
    const double rear_x = px * kResolution - 0.050 - kPadding;
    const double d = rear_x - 52 * kResolution;
    EXPECT_NEAR(checker.getOutlineClearance(px, py, bin), d, 0.25 * kResolution);
    EXPECT_FALSE(checker.inCollision(px, py, bin, true));
    EXPECT_NEAR(checker.getCost(), formula(costmap_ros, d), costTolerance(costmap_ros, d));
  }
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (b, checker part) Off: every pose costs exactly its cell's cost, and validity is the same
// as with the option on
TEST(FootprintClearanceCost, off_is_the_cell_cost_and_validity_never_changes)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_off");
  auto costmap_ros = inflatedCostmap("clearance_off_map");
  Cells lethal = column(60, 20, 80);
  const Cells extra = row(30, 10, 40);
  lethal.insert(lethal.end(), extra.begin(), extra.end());
  paint(costmap_ros, lethal, true);
  auto costmap = costmap_ros->getCostmap();

  auto off = makeChecker(costmap_ros, node, false);
  auto on = makeChecker(costmap_ros, node, true);
  EXPECT_FALSE(off.footprintClearanceCostActive());
  EXPECT_EQ(off.getClearanceFieldBuilds(), 0u);
  unsigned int raised = 0;
  for (float x = 1.25f; x < 99.0f; x += 1.5f) {
    for (float y = 1.25f; y < 99.0f; y += 1.5f) {
      for (unsigned int bin = 0; bin < kBins; bin += 7) {
        const bool off_collides = off.inCollision(x, y, static_cast<float>(bin), true);
        const float off_cost = off.getCost();
        const bool on_collides = on.inCollision(x, y, static_cast<float>(bin), true);
        const float on_cost = on.getCost();
        ASSERT_EQ(off_collides, on_collides) << x << " " << y << " " << bin;
        ASSERT_EQ(
          off_cost, static_cast<float>(costmap->getCost(
            static_cast<unsigned int>(x), static_cast<unsigned int>(y))));
        if (!on_collides) {
          ASSERT_GE(on_cost, off_cost);
          raised += on_cost > off_cost ? 1 : 0;
        }
      }
    }
  }
  EXPECT_GT(raised, 0u);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (c) Cutoff: an outline more than the cutoff (inflation radius - inscribed radius) clear
// gets nothing from the outline term; one cell inside it gets the curve's value
TEST(FootprintClearanceCost, outline_beyond_the_cutoff_costs_nothing)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_cutoff");
  auto costmap_ros = inflatedCostmap("clearance_cutoff_map");
  const Cells wall = row(60, 0, 99);
  paint(costmap_ros, wall, false);
  auto checker = makeChecker(costmap_ros, node, true);
  const double cutoff = kInflationRadius - costmap_ros->getLayeredCostmap()->getInscribedRadius();
  const double side = 0.151 + kPadding;

  // Left side one cell beyond the cutoff
  const double y_out = (60 * kResolution - side - cutoff - kResolution) / kResolution;
  ASSERT_GT(checker.getOutlineClearance(50.5f, static_cast<float>(y_out), 0.0f), cutoff);
  EXPECT_EQ(checker.getFootprintClearanceCost(50.5f, static_cast<float>(y_out), 0.0f), 0.0f);
  EXPECT_FALSE(checker.inCollision(50.5f, static_cast<float>(y_out), 0.0f, true));
  EXPECT_EQ(checker.getCost(), 0.0f);

  // One cell inside it
  const double y_in = (60 * kResolution - side - cutoff + kResolution) / kResolution;
  const double d_in = cutoff - kResolution;
  EXPECT_NEAR(
    checker.getFootprintClearanceCost(50.5f, static_cast<float>(y_in), 0.0f),
    formula(costmap_ros, d_in), costTolerance(costmap_ros, d_in));
  EXPECT_GT(checker.getFootprintClearanceCost(50.5f, static_cast<float>(y_in), 0.0f), 0.0f);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (d) The field is rebuilt when the costmap's cells change in place (same costmap object,
// changed cells), and only then
TEST(FootprintClearanceCost, field_is_rebuilt_after_an_in_place_change)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_cache");
  auto costmap_ros = inflatedCostmap("clearance_cache_map");
  paint(costmap_ros, column(80, 0, 99), false);
  auto checker = makeChecker(costmap_ros, node, true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 1u);
  EXPECT_NEAR(checker.getClearanceDistance(20.5f, 50.5f), 59.5 * kResolution, 1e-5);

  // Same contents: no rebuild
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 1u);

  // One cell changed in place, same costmap object
  auto * costmap = costmap_ros->getCostmap();
  ASSERT_EQ(checker.getCostmap(), costmap);
  costmap->setCost(30, 50, LETHAL_OBSTACLE);
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);
  EXPECT_NEAR(checker.getClearanceDistance(20.5f, 50.5f), 9.5 * kResolution, 1e-5);
  // The convention is the distance to the cell's edge, also on a diagonal: from the centre
  // of (33, 54) to the corner of (30, 50) is (2.5, 3.5) cells
  EXPECT_NEAR(
    checker.getClearanceDistance(33.5f, 54.5f), std::hypot(2.5, 3.5) * kResolution, 1e-5);

  // A cost that is not an obstacle does not change the field: no rebuild
  costmap->setCost(10, 10, 100);
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);

  // The unknown rule changing (allow_unknown) with no unknown cell: same obstacles, no rebuild
  checker.prepareFootprintClearanceCost(false);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);
  // With an unknown cell, the rule decides whether it is an obstacle: rebuilt on each change
  costmap->setCost(20, 60, NO_INFORMATION);
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);
  checker.prepareFootprintClearanceCost(false);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 3u);
  EXPECT_NEAR(checker.getClearanceDistance(20.5f, 50.5f), 9.5 * kResolution, 1e-5);
  EXPECT_NEAR(checker.getClearanceDistance(20.5f, 57.5f), 2.5 * kResolution, 1e-5);
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 4u);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (d, T1) The grid moving with byte-identical cells is a change, and so is a new resolution
TEST(FootprintClearanceCost, field_is_rebuilt_when_the_grid_moves_or_is_rescaled)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_grid");
  auto costmap_ros = inflatedCostmap("clearance_grid_map");
  auto * costmap = costmap_ros->getCostmap();
  paint(costmap_ros, column(80, 0, 99), false);
  const std::vector<unsigned char> cells(
    costmap->getCharMap(), costmap->getCharMap() + 100 * 100);
  auto checker = makeChecker(costmap_ros, node, true);
  ASSERT_EQ(checker.getClearanceFieldBuilds(), 1u);

  // Same size and resolution, origin moved, the same bytes
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, kResolution, 1.0, 0.0);
  paint(costmap_ros, column(80, 0, 99), false);
  ASSERT_TRUE(std::equal(cells.begin(), cells.end(), costmap->getCharMap()));
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);

  // Same size and origin, another resolution, the same bytes: the field (in metres) scales
  const double coarse = 2.0 * kResolution;
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, coarse, 1.0, 0.0);
  paint(costmap_ros, column(80, 0, 99), false);
  ASSERT_TRUE(std::equal(cells.begin(), cells.end(), costmap->getCharMap()));
  checker.prepareFootprintClearanceCost(true);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 3u);
  EXPECT_NEAR(checker.getClearanceDistance(20.5f, 50.5f), 59.5 * coarse, 1e-5);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (T4) The whole field against brute force on small random grids: every cell centre reads
// the exact distance to the nearest obstacle cell's square
TEST(FootprintClearanceCost, field_matches_brute_force_on_random_grids)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_random");
  auto costmap_ros = inflatedCostmap("clearance_random_map");
  auto * costmap = costmap_ros->getCostmap();
  std::mt19937 random(20261230u);
  for (int trial = 0; trial != 200; trial++) {
    const unsigned int size_x = 1 + random() % 23;
    const unsigned int size_y = 1 + random() % 23;
    costmap_ros->getLayeredCostmap()->resizeMap(size_x, size_y, kResolution, 0.0, 0.0);
    const unsigned int percent = 1 + random() % 35;
    const bool traverse_unknown = random() % 2 == 0;
    Cells obstacles;
    for (unsigned int x = 0; x != size_x; x++) {
      for (unsigned int y = 0; y != size_y; y++) {
        unsigned char cost = FREE_SPACE;
        const unsigned int roll = random() % 100;
        if (roll < percent) {
          cost = (roll % 3 == 0) ? NO_INFORMATION : LETHAL_OBSTACLE;
        } else if (roll < percent + 10) {
          cost = static_cast<unsigned char>(1 + random() % 252);
        }
        costmap->setCost(x, y, cost);
        if (cost == LETHAL_OBSTACLE || (cost == NO_INFORMATION && !traverse_unknown)) {
          obstacles.emplace_back(x, y);
        }
      }
    }
    auto checker = makeChecker(costmap_ros, node, true, traverse_unknown);
    for (unsigned int x = 0; x != size_x; x++) {
      for (unsigned int y = 0; y != size_y; y++) {
        double expected = std::numeric_limits<double>::infinity();
        for (const auto & c : obstacles) {
          const double dx = std::max(std::abs(static_cast<double>(x) - c.first) - 0.5, 0.0);
          const double dy = std::max(std::abs(static_cast<double>(y) - c.second) - 0.5, 0.0);
          expected = std::min(expected, std::hypot(dx, dy) * kResolution);
        }
        const float read = checker.getClearanceDistance(x + 0.5f, y + 0.5f);
        if (std::isinf(expected)) {
          ASSERT_TRUE(std::isinf(read)) << trial << ": " << x << ", " << y;
        } else {
          ASSERT_NEAR(read, expected, 1e-5) << trial << ": " << x << ", " << y;
        }
      }
    }
  }
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (T6) A field whose size does not match the grid it is indexed with reads free, not out of
// bounds (the state a failed rebuild must never leave behind)
class FieldProbe : public nav2_smac_planner::GridCollisionChecker
{
public:
  using GridCollisionChecker::GridCollisionChecker;
  void shrinkField() {clearance_field_.resize(clearance_field_.size() / 2);}
  bool fieldValid() const {return clearance_field_valid_;}
};

TEST(FootprintClearanceCost, mismatched_field_size_reads_free)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_guard");
  auto costmap_ros = inflatedCostmap("clearance_guard_map");
  paint(costmap_ros, column(80, 0, 99), false);
  FieldProbe checker(costmap_ros, kBins, node);
  checker.setFootprint(costmap_ros->getRobotFootprint(), false, 0.0);
  checker.setFootprintClearanceCost(true);
  checker.prepareFootprintClearanceCost(true);
  ASSERT_TRUE(checker.fieldValid());
  ASSERT_NEAR(checker.getClearanceDistance(70.5f, 90.5f), 9.5 * kResolution, 1e-5);
  checker.shrinkField();
  EXPECT_TRUE(std::isinf(checker.getClearanceDistance(70.5f, 90.5f)));
  EXPECT_TRUE(std::isinf(checker.getClearanceDistance(10.5f, 10.5f)));
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (e) An A* course past the corner of a block: with the option on, the plan's outline
// clearance at the corner rises. With it off, the plan is bit-identical to a checker that
// never had the option set (b), also after it was on and off again.
TEST(FootprintClearanceCost, a_star_nose_clearance_rises_at_a_block_corner)
{
  using Node = nav2_smac_planner::NodeHybrid;
  auto lnode = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_a_star");
  auto costmap_ros = inflatedCostmap("clearance_a_star_map", 160, 100);
  // A block whose lower-left corner is 1.45 cells above the straight path's left side
  Cells block;
  for (unsigned int x = 70; x <= 90; x++) {
    for (unsigned int y = 40; y <= 70; y++) {
      block.emplace_back(x, y);
    }
  }
  paint(costmap_ros, block, true);

  nav2_smac_planner::SearchInfo info;
  info.change_penalty = 0.0;
  info.non_straight_penalty = 1.05;
  info.reverse_penalty = 2.0;
  info.minimum_turning_radius = 20.0f;  // 0.4 m in cells
  info.retrospective_penalty = 0.015;
  info.analytic_expansion_max_length = 10.0f;  // short final shots: the course is A*
  info.analytic_expansion_ratio = 3.5;
  info.cost_penalty = 2.0;

  auto plan = [&](nav2_smac_planner::GridCollisionChecker & checker) {
      nav2_smac_planner::AStarAlgorithm<Node> a_star(
        nav2_smac_planner::MotionModel::DUBIN, info);
      int max_iterations = 1000000, on_approach = 1000, terminal_interval = 5000;
      a_star.initialize(
        true, max_iterations, on_approach, terminal_interval, 30.0, 401, kBins);
      a_star.setCollisionChecker(&checker);
      a_star.setStart(15.5f, 30.5f, 0u);
      a_star.setGoal(135.5f, 30.5f, 0u, 0.0f);
      Node::CoordinateVector path;
      int iterations = 0;
      EXPECT_TRUE(a_star.createPath(path, iterations, 0.0f, []() {return false;}));
      Node::destroyStaticAssets();
      return path;
    };
  auto clearance = [&](const Node::CoordinateVector & path) {
      double best = std::numeric_limits<double>::infinity();
      for (const auto & p : path) {
        best = std::min(
          best, bruteOutlineClearance(
            costmap_ros, block, p.x, p.y, p.theta * 2.0 * M_PI / kBins));
      }
      return best;
    };

  const float skip = static_cast<float>(nav2_smac_planner::findCircumscribedCost(costmap_ros));
  nav2_smac_planner::GridCollisionChecker untouched(costmap_ros, kBins, lnode);
  untouched.setFootprint(costmap_ros->getRobotFootprint(), false, skip);
  const auto path_today = plan(untouched);

  nav2_smac_planner::GridCollisionChecker checker(costmap_ros, kBins, lnode);
  checker.setFootprint(costmap_ros->getRobotFootprint(), false, skip);
  checker.setFootprintClearanceCost(true);
  checker.prepareFootprintClearanceCost(true);
  const auto path_on = plan(checker);
  checker.setFootprintClearanceCost(false);
  checker.prepareFootprintClearanceCost(true);
  const auto path_off = plan(checker);

  // (b) Off is today's plan, bit for bit
  ASSERT_EQ(path_off.size(), path_today.size());
  for (size_t i = 0; i != path_today.size(); i++) {
    EXPECT_EQ(path_off[i].x, path_today[i].x);
    EXPECT_EQ(path_off[i].y, path_today[i].y);
    EXPECT_EQ(path_off[i].theta, path_today[i].theta);
  }

  // (e) On keeps the outline farther from the block corner
  const double today = clearance(path_today);
  const double on = clearance(path_on);
  std::printf(
    "outline clearance at the block: off %.4f m, on %.4f m (%zu / %zu poses)\n",
    today, on, path_today.size(), path_on.size());
  EXPECT_GT(on, today + kResolution);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (f) Unknown cells are obstacles of the field only when unknown space may not be traversed
TEST(FootprintClearanceCost, unknown_is_a_source_only_when_not_traversable)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_unknown");
  auto costmap_ros = inflatedCostmap("clearance_unknown_map");
  paint(costmap_ros, {}, false);
  auto * costmap = costmap_ros->getCostmap();
  for (unsigned int x = 0; x != 100; x++) {
    costmap->setCost(x, 44, NO_INFORMATION);
  }
  const float px = 30.5f, py = 30.5f;
  const double d = 44 * kResolution - (py * kResolution + 0.151 + kPadding);

  auto checker = makeChecker(costmap_ros, node, true, true /*traverse unknown*/);
  EXPECT_TRUE(std::isinf(checker.getClearanceDistance(px, py)));
  EXPECT_EQ(checker.getFootprintClearanceCost(px, py, 0.0f), 0.0f);

  checker.prepareFootprintClearanceCost(false /*unknown is not traversable*/);
  EXPECT_EQ(checker.getClearanceFieldBuilds(), 2u);
  EXPECT_NEAR(checker.getOutlineClearance(px, py, 0.0f), d, 0.25 * kResolution);
  EXPECT_NEAR(
    checker.getFootprintClearanceCost(px, py, 0.0f), formula(costmap_ros, d),
    costTolerance(costmap_ros, d));
  EXPECT_FALSE(checker.inCollision(px, py, 0.0f, false));
  EXPECT_NEAR(checker.getCost(), formula(costmap_ros, d), costTolerance(costmap_ros, d));

  // Off the map reads free
  EXPECT_TRUE(std::isinf(checker.getClearanceDistance(-0.5f, 50.0f)));
  EXPECT_TRUE(std::isinf(checker.getClearanceDistance(50.0f, 100.0f)));
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// (g) R1: the skip gate is the distance field, not the pose cell's cost. With the axle
// 0.45 m from a wall (beyond the 0.38 m inflation radius: cell cost 0) and the nose toward
// it, the outline is 0.144 m clear and costs the curve's value.
TEST(FootprintClearanceCost, nose_toward_a_wall_counts_beyond_the_inflation_radius)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_gate");
  auto costmap_ros = inflatedCostmap("clearance_gate_map");
  paint(costmap_ros, column(43, 0, 99), true);
  auto checker = makeChecker(costmap_ros, node, true);
  const float px = 20.5f, py = 50.5f;
  ASSERT_NEAR((43 - px) * kResolution, 0.45, 1e-9);
  ASSERT_EQ(costmap_ros->getCostmap()->getCost(20, 50), FREE_SPACE);  // the pose is in cell 20
  const double d = 43 * kResolution - (px * kResolution + 0.276 + kPadding);

  EXPECT_FALSE(checker.inCollision(px, py, 0.0f, true));
  EXPECT_GT(checker.getCost(), 0.0f);
  EXPECT_NEAR(checker.getCost(), formula(costmap_ros, d), costTolerance(costmap_ros, d));
  // Facing away the outline is beyond the cutoff
  EXPECT_FALSE(checker.inCollision(px, py, 36.0f, true));
  EXPECT_EQ(checker.getCost(), 0.0f);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// Radius (circular) footprints have no outline: the option does nothing there
TEST(FootprintClearanceCost, radius_footprint_is_untouched)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("clearance_radius");
  auto costmap_ros = inflatedCostmap("clearance_radius_map");
  paint(costmap_ros, column(40, 0, 99), true);
  nav2_smac_planner::GridCollisionChecker checker(costmap_ros, kBins, node);
  checker.setFootprint(costmap_ros->getRobotFootprint(), true /*radius*/, 0.0);
  checker.setFootprintClearanceCost(true);
  checker.prepareFootprintClearanceCost(true);
  EXPECT_FALSE(checker.footprintClearanceCostActive());
  EXPECT_FALSE(checker.inCollision(30.5f, 50.5f, 0.0f, true));
  EXPECT_EQ(checker.getCost(), static_cast<float>(costmap_ros->getCostmap()->getCost(30, 50)));
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}
