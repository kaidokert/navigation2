// Copyright (c) 2026 Kaido Kert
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

#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav2_amcl/amcl_node.hpp"
#include "nav2_amcl/map/map.hpp"
#include "rclcpp/rclcpp.hpp"

class RclCppFixture
{
public:
  RclCppFixture() {rclcpp::init(0, nullptr);}
  ~RclCppFixture() {rclcpp::shutdown();}
};
RclCppFixture g_rclcppfixture;

// Exposes the protected pieces under test. No lifecycle transition and no ROS graph traffic:
// readParameters() is the parameter read on_configure() does (initParameters), convert() is
// the conversion mapReceived() does, setParameters() is the callback installed on activate.
class AmclNodeShim : public nav2_amcl::AmclNode
{
public:
  explicit AmclNodeShim(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : nav2_amcl::AmclNode(options) {}
  void readParameters() {initParameters();}
  map_t * convert(const nav_msgs::msg::OccupancyGrid & msg) {return convertMap(msg);}
  rcl_interfaces::msg::SetParametersResult setParameters(
    const std::vector<rclcpp::Parameter> & parameters)
  {
    return dynamicParametersCallback(parameters);
  }
  bool cornerConvention() const {return map_origin_is_cell_corner_;}
  double alpha1() const {return alpha1_;}
};

static std::shared_ptr<AmclNodeShim> makeNode(bool corner)
{
  rclcpp::NodeOptions options;
  options.parameter_overrides({rclcpp::Parameter("map_origin_is_cell_corner", corner)});
  auto node = std::make_shared<AmclNodeShim>(options);
  node->readParameters();
  return node;
}

static nav_msgs::msg::OccupancyGrid makeGrid(
  unsigned int width, unsigned int height, double resolution, double ox, double oy)
{
  nav_msgs::msg::OccupancyGrid grid;
  grid.info.width = width;
  grid.info.height = height;
  grid.info.resolution = resolution;
  grid.info.origin.position.x = ox;
  grid.info.origin.position.y = oy;
  grid.info.origin.orientation.w = 1.0;
  grid.data.assign(width * height, 0);
  return grid;
}

constexpr double kOx = -0.846;
constexpr double kOy = 9.168;

// nav_msgs/MapMetaData: info.origin is the lower-left corner of cell (0, 0). Cell i spans
// [origin + i * res, origin + (i + 1) * res) and its centre is at origin + (i + 0.5) * res,
// the convention of nav2_map_server and nav2_costmap_2d (Costmap2D::mapToWorld).
// Returns one line per violation of that convention (empty: the map follows it).
static std::vector<std::string> cornerConventionViolations(
  map_t * map, double ox, double oy, double res, int width, int height)
{
  std::vector<std::string> out;
  auto fail = [&out](const std::string & what) {out.push_back(what);};
  const std::vector<double> fracs = {1e-3, 0.25, 0.5, 0.75, 1.0 - 1e-3};
  for (int i = 0; i < width; i++) {
    if (std::fabs(MAP_WXGX(map, i) - (ox + (i + 0.5) * res)) > 1e-9) {
      std::ostringstream s;
      s << "column " << i << " centre at " << MAP_WXGX(map, i);
      fail(s.str());
    }
    for (double frac : fracs) {
      const int got = static_cast<int>(MAP_GXWX(map, ox + (i + frac) * res));
      if (got != i) {
        std::ostringstream s;
        s << "column " << i << " fraction " << frac << " maps to " << got;
        fail(s.str());
      }
    }
  }
  for (int j = 0; j < height; j++) {
    if (std::fabs(MAP_WYGY(map, j) - (oy + (j + 0.5) * res)) > 1e-9) {
      std::ostringstream s;
      s << "row " << j << " centre at " << MAP_WYGY(map, j);
      fail(s.str());
    }
    for (double frac : fracs) {
      const int got = static_cast<int>(MAP_GYWY(map, oy + (j + frac) * res));
      if (got != j) {
        std::ostringstream s;
        s << "row " << j << " fraction " << frac << " maps to " << got;
        fail(s.str());
      }
    }
  }
  // just outside the grid on each side is not a valid cell, just inside is
  if (MAP_VALID(map, MAP_GXWX(map, ox - 1e-3 * res), 0)) {fail("left edge");}
  if (MAP_VALID(map, MAP_GXWX(map, ox + (width + 1e-3) * res), 0)) {fail("right edge");}
  if (MAP_VALID(map, 0, MAP_GYWY(map, oy - 1e-3 * res))) {fail("bottom edge");}
  if (MAP_VALID(map, 0, MAP_GYWY(map, oy + (height + 1e-3) * res))) {fail("top edge");}
  if (!MAP_VALID(map, MAP_GXWX(map, ox + 1e-3 * res), MAP_GYWY(map, oy + 1e-3 * res))) {
    fail("lower-left corner cell");
  }
  if (!MAP_VALID(
      map, MAP_GXWX(map, ox + (width - 1e-3) * res), MAP_GYWY(map, oy + (height - 1e-3) * res)))
  {
    fail("upper-right corner cell");
  }
  return out;
}

static std::string joinFirst(const std::vector<std::string> & v, size_t n = 10)
{
  std::string s;
  for (size_t k = 0; k < v.size() && k < n; k++) {
    s += v[k] + "\n";
  }
  return s;
}

static const std::vector<std::pair<int, int>> kSizes = {{8, 6}, {7, 5}, {169, 4}};

TEST(MapOriginParameter, DefaultIsFalse)
{
  auto node = std::make_shared<AmclNodeShim>();
  node->readParameters();
  EXPECT_FALSE(node->cornerConvention());
  EXPECT_FALSE(node->get_parameter("map_origin_is_cell_corner").as_bool());
  EXPECT_TRUE(makeNode(true)->cornerConvention());
}

// (a) false reproduces nav2_amcl 1.3.14: origin + (size / 2) * scale, integer size / 2,
// bit for bit, and its cell lookups (cell i centred on info.origin + i * res).
TEST(MapOriginCentre, FalseIsUpstream_1_3_14)
{
  auto node = makeNode(false);
  for (const auto & [w, h] : kSizes) {
    const auto grid = makeGrid(w, h, 0.02, kOx, kOy);
    map_t * map = node->convert(grid);
    ASSERT_NE(map, nullptr);
    // the 1.3.14 expressions, evaluated the same way (int size / 2 times double scale)
    const double scale = grid.info.resolution;
    const int size_x = grid.info.width, size_y = grid.info.height;
    const double origin_x = grid.info.origin.position.x + (size_x / 2) * scale;
    const double origin_y = grid.info.origin.position.y + (size_y / 2) * scale;
    EXPECT_EQ(map->origin_x, origin_x) << w << "x" << h;
    EXPECT_EQ(map->origin_y, origin_y) << w << "x" << h;
    EXPECT_EQ(map->scale, scale);

    for (int i = 0; i < w; i++) {
      EXPECT_NEAR(MAP_WXGX(map, i), kOx + i * scale, 1e-9) << "column " << i;
      for (double frac : {-0.45, -0.25, 0.0, 0.25, 0.45}) {
        const double x = kOx + (i + frac) * scale;
        EXPECT_EQ(MAP_GXWX(map, x), floor((x - origin_x) / scale + 0.5) + size_x / 2);
        EXPECT_EQ(static_cast<int>(MAP_GXWX(map, x)), i) << "column " << i << " frac " << frac;
      }
    }
    for (int j = 0; j < h; j++) {
      EXPECT_NEAR(MAP_WYGY(map, j), kOy + j * scale, 1e-9) << "row " << j;
      for (double frac : {-0.45, -0.25, 0.0, 0.25, 0.45}) {
        const double y = kOy + (j + frac) * scale;
        EXPECT_EQ(MAP_GYWY(map, y), floor((y - origin_y) / scale + 0.5) + size_y / 2);
        EXPECT_EQ(static_cast<int>(MAP_GYWY(map, y)), j) << "row " << j << " frac " << frac;
      }
    }
    map_free(map);
  }
}

// (b) true follows the message definition: centre of cell i at origin + (i + 0.5) * res,
// and a point just inside any corner of a cell maps to that cell.
TEST(MapOriginCorner, TrueFollowsMapMetaData)
{
  auto node = makeNode(true);
  for (const auto & [w, h] : kSizes) {
    const auto grid = makeGrid(w, h, 0.02, kOx, kOy);
    const double res = grid.info.resolution;  // float32 in the message
    map_t * map = node->convert(grid);
    ASSERT_NE(map, nullptr);
    EXPECT_EQ(map->origin_x, kOx + (w / 2 + 0.5) * res);
    EXPECT_EQ(map->origin_y, kOy + (h / 2 + 0.5) * res);
    const auto violations = cornerConventionViolations(map, kOx, kOy, res, w, h);
    EXPECT_TRUE(violations.empty())
      << w << "x" << h << ": " << violations.size() << " violations\n" << joinFirst(violations);
    map_free(map);
  }
}

// (c) The check in (b) is falsifiable: the upstream conversion fails it, on cell centres
// (half a cell off) and on points in the upper half of each cell (read as the next cell).
TEST(MapOriginCorner, UpstreamConversionFailsTheCornerCheck)
{
  auto node = makeNode(false);
  for (const auto & [w, h] : kSizes) {
    const auto grid = makeGrid(w, h, 0.02, kOx, kOy);
    const double res = grid.info.resolution;
    map_t * map = node->convert(grid);
    ASSERT_NE(map, nullptr);
    const auto violations = cornerConventionViolations(map, kOx, kOy, res, w, h);
    EXPECT_FALSE(violations.empty()) << w << "x" << h;
    // every cell centre is off, and at least the 0.75 and 0.999 fractions of each cell miss
    size_t centres = 0;
    for (const auto & v : violations) {
      if (v.find("centre") != std::string::npos) {centres++;}
    }
    EXPECT_EQ(centres, static_cast<size_t>(w + h)) << w << "x" << h;
    EXPECT_GE(violations.size(), static_cast<size_t>(3 * (w + h))) << w << "x" << h;
    map_free(map);
  }
}

// One occupied cell: every world point inside it, and no point of its neighbours, reads as
// occupied through the lookup the likelihood field model uses (MAP_GXWX + MAP_INDEX), and
// the obstacle distance from map_update_cspace is zero there.
TEST(MapOriginCorner, OccupiedCellIsWhereTheMessagePutsIt)
{
  const int w = 10, h = 8, ci = 3, cj = 5;
  auto grid = makeGrid(w, h, 0.02, kOx, kOy);
  const double res = grid.info.resolution;
  grid.data[cj * w + ci] = 100;
  auto node = makeNode(true);
  map_t * map = node->convert(grid);
  ASSERT_NE(map, nullptr);
  map_update_cspace(map, 0.1);

  for (double fx : {0.05, 0.5, 0.95}) {
    for (double fy : {0.05, 0.5, 0.95}) {
      for (int di = -1; di <= 1; di++) {
        for (int dj = -1; dj <= 1; dj++) {
          const int gi = MAP_GXWX(map, kOx + (ci + di + fx) * res);
          const int gj = MAP_GYWY(map, kOy + (cj + dj + fy) * res);
          ASSERT_TRUE(MAP_VALID(map, gi, gj));
          const map_cell_t & cell = map->cells[MAP_INDEX(map, gi, gj)];
          const bool inside = di == 0 && dj == 0;
          EXPECT_EQ(cell.occ_state, inside ? +1 : -1)
            << "offset " << di << "," << dj << " fraction " << fx << "," << fy;
          if (inside) {
            EXPECT_NEAR(cell.occ_dist, 0.0, 1e-9);
          } else {
            EXPECT_GT(cell.occ_dist, 0.5 * res);
          }
        }
      }
    }
  }
  map_free(map);
}

// A runtime change is rejected as a whole (no other parameter of the request is applied);
// setting the current value is not a change and is accepted.
TEST(MapOriginParameter, RuntimeChangeRejected)
{
  auto node = makeNode(false);
  const double alpha1 = node->alpha1();
  auto result = node->setParameters(
    {rclcpp::Parameter("alpha1", alpha1 + 0.3),
      rclcpp::Parameter("map_origin_is_cell_corner", true)});
  EXPECT_FALSE(result.successful);
  EXPECT_NE(result.reason.find("map_origin_is_cell_corner"), std::string::npos) << result.reason;
  EXPECT_FALSE(node->cornerConvention());
  EXPECT_EQ(node->alpha1(), alpha1);

  result = node->setParameters({rclcpp::Parameter("map_origin_is_cell_corner", false)});
  EXPECT_TRUE(result.successful) << result.reason;
  EXPECT_FALSE(node->cornerConvention());

  auto corner = makeNode(true);
  result = corner->setParameters({rclcpp::Parameter("map_origin_is_cell_corner", false)});
  EXPECT_FALSE(result.successful);
  EXPECT_TRUE(corner->cornerConvention());
}
