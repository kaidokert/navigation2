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

class AmclNodeShim : public nav2_amcl::AmclNode
{
public:
  map_t * convert(const nav_msgs::msg::OccupancyGrid & msg) {return convertMap(msg);}
};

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

// nav_msgs/MapMetaData: info.origin is the lower-left corner of cell (0, 0). Cell i spans
// [origin + i * res, origin + (i + 1) * res) and its centre is at origin + (i + 0.5) * res,
// the convention of nav2_map_server and nav2_costmap_2d (Costmap2D::mapToWorld).
static void checkGrid(unsigned int width, unsigned int height)
{
  const double ox = -0.846, oy = 9.168;
  const auto grid = makeGrid(width, height, 0.02, ox, oy);
  const double res = grid.info.resolution;  // float32 in the message
  auto node = std::make_shared<AmclNodeShim>();
  map_t * map = node->convert(grid);
  ASSERT_NE(map, nullptr);

  for (int i = 0; i < static_cast<int>(width); i++) {
    // cell centre
    EXPECT_NEAR(MAP_WXGX(map, i), ox + (i + 0.5) * res, 1e-9) << "column " << i;
    // every point of the cell maps back to the cell (the old code put the upper half in i + 1)
    for (double frac : {0.05, 0.25, 0.5, 0.75, 0.95}) {
      EXPECT_EQ(static_cast<int>(MAP_GXWX(map, ox + (i + frac) * res)), i)
        << "column " << i << " fraction " << frac;
    }
  }
  for (int j = 0; j < static_cast<int>(height); j++) {
    EXPECT_NEAR(MAP_WYGY(map, j), oy + (j + 0.5) * res, 1e-9) << "row " << j;
    for (double frac : {0.05, 0.25, 0.5, 0.75, 0.95}) {
      EXPECT_EQ(static_cast<int>(MAP_GYWY(map, oy + (j + frac) * res)), j)
        << "row " << j << " fraction " << frac;
    }
  }

  // just outside the grid on each side is not a valid cell
  EXPECT_FALSE(MAP_VALID(map, MAP_GXWX(map, ox - 0.05 * res), 0));
  EXPECT_FALSE(MAP_VALID(map, MAP_GXWX(map, ox + (width + 0.05) * res), 0));
  EXPECT_FALSE(MAP_VALID(map, 0, MAP_GYWY(map, oy - 0.05 * res)));
  EXPECT_FALSE(MAP_VALID(map, 0, MAP_GYWY(map, oy + (height + 0.05) * res)));
  // just inside is
  EXPECT_TRUE(MAP_VALID(map, MAP_GXWX(map, ox + 0.05 * res), MAP_GYWY(map, oy + 0.05 * res)));
  EXPECT_TRUE(
    MAP_VALID(
      map, MAP_GXWX(map, ox + (width - 0.05) * res), MAP_GYWY(map, oy + (height - 0.05) * res)));

  map_free(map);
}

// One occupied cell: every world point inside it, and no point of its neighbours, reads as
// occupied through the lookup the likelihood field model uses (MAP_GXWX + MAP_INDEX), and
// the obstacle distance from map_update_cspace is zero there.
TEST(MapOrigin, OccupiedCellIsWhereTheMessagePutsIt)
{
  const double ox = -0.846, oy = 9.168;
  const int w = 10, h = 8, ci = 3, cj = 5;
  auto grid = makeGrid(w, h, 0.02, ox, oy);
  const double res = grid.info.resolution;
  grid.data[cj * w + ci] = 100;
  auto node = std::make_shared<AmclNodeShim>();
  map_t * map = node->convert(grid);
  ASSERT_NE(map, nullptr);
  map_update_cspace(map, 0.1);

  for (double fx : {0.05, 0.5, 0.95}) {
    for (double fy : {0.05, 0.5, 0.95}) {
      for (int di = -1; di <= 1; di++) {
        for (int dj = -1; dj <= 1; dj++) {
          const int gi = MAP_GXWX(map, ox + (ci + di + fx) * res);
          const int gj = MAP_GYWY(map, oy + (cj + dj + fy) * res);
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

TEST(MapOrigin, EvenSize)
{
  checkGrid(8, 6);
}

TEST(MapOrigin, OddSize)
{
  checkGrid(7, 5);
}

TEST(MapOrigin, MixedSize)
{
  checkGrid(169, 4);
}
