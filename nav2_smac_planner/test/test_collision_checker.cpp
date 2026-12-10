// Copyright (c) 2020 Shivang Patel
// Copyright (c) 2020 Samsung Research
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

#include <string>
#include <vector>
#include <memory>
#include <cmath>

#include "gtest/gtest.h"
#include "nav2_costmap_2d/inflation_layer.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/utils.hpp"
#include "nav2_util/lifecycle_node.hpp"

using namespace nav2_costmap_2d;  // NOLINT

class RclCppFixture
{
public:
  RclCppFixture() {rclcpp::init(0, nullptr);}
  ~RclCppFixture() {rclcpp::shutdown();}
};
RclCppFixture g_rclcppfixture;

TEST(collision_footprint, test_basic)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testA");
  nav2_costmap_2d::Costmap2D * costmap_ = new nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);

  geometry_msgs::msg::Point p1;
  p1.x = -0.5;
  p1.y = 0.0;
  geometry_msgs::msg::Point p2;
  p2.x = 0.0;
  p2.y = 0.5;
  geometry_msgs::msg::Point p3;
  p3.x = 0.5;
  p3.y = 0.0;
  geometry_msgs::msg::Point p4;
  p4.x = 0.0;
  p4.y = -0.5;

  nav2_costmap_2d::Footprint footprint = {p1, p2, p3, p4};

  // Convert raw costmap into a costmap ros object
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = *costmap_;

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(footprint, false /*use footprint*/, 0.0);
  collision_checker.inCollision(5.0, 5.0, 0.0, false);
  float cost = collision_checker.getCost();
  EXPECT_NEAR(cost, 0.0, 0.001);
  delete costmap_;
}

TEST(collision_footprint, test_point_cost)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testB");
  nav2_costmap_2d::Costmap2D * costmap_ = new nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);

  // Convert raw costmap into a costmap ros object
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = *costmap_;

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  nav2_costmap_2d::Footprint footprint;
  collision_checker.setFootprint(footprint, true /*radius / pointcose*/, 0.0);

  collision_checker.inCollision(5.0, 5.0, 0.0, false);
  float cost = collision_checker.getCost();
  EXPECT_NEAR(cost, 0.0, 0.001);
  delete costmap_;
}

TEST(collision_footprint, out_of_map_query_does_not_reuse_previous_cost)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("out_of_map_cost_test");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(10, 10, 0.1, 0.0, 0.0);

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(nav2_costmap_2d::Footprint(), true, 0.0);

  EXPECT_FALSE(collision_checker.inCollision(5.0f, 5.0f, 0.0f, false));
  EXPECT_FLOAT_EQ(collision_checker.getCost(), 0.0f);
  EXPECT_TRUE(collision_checker.inCollision(-1.0f, 5.0f, 0.0f, false));
  EXPECT_TRUE(std::isnan(collision_checker.getCost()));

  EXPECT_TRUE(collision_checker.inCollision(10.0f, 5.0f, 0.0f, false));
  EXPECT_TRUE(std::isnan(collision_checker.getCost()));
  EXPECT_TRUE(collision_checker.inCollision(5.0f, 10.0f, 0.0f, false));
  EXPECT_TRUE(std::isnan(collision_checker.getCost()));
  EXPECT_TRUE(collision_checker.inCollision(9.6f, 5.0f, 0.0f, false));
  EXPECT_TRUE(std::isnan(collision_checker.getCost()));
}

TEST(collision_footprint, test_world_to_map)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testC");
  nav2_costmap_2d::Costmap2D * costmap_ = new nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);

  // Convert raw costmap into a costmap ros object
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = *costmap_;

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  nav2_costmap_2d::Footprint footprint;
  collision_checker.setFootprint(footprint, true /*radius / point cost*/, 0.0);

  unsigned int x, y;

  collision_checker.worldToMap(1.0, 1.0, x, y);

  collision_checker.inCollision(x, y, 0.0, false);
  float cost = collision_checker.getCost();

  EXPECT_NEAR(cost, 0.0, 0.001);

  costmap->setCost(50, 50, 200);
  collision_checker.worldToMap(5.0, 5.0, x, y);

  collision_checker.inCollision(x, y, 0.0, false);
  EXPECT_NEAR(collision_checker.getCost(), 200.0, 0.001);
  delete costmap_;
}

TEST(collision_footprint, test_footprint_at_pose_with_movement)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testD");
  nav2_costmap_2d::Costmap2D * costmap_ = new nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 254);

  for (unsigned int i = 40; i <= 60; ++i) {
    for (unsigned int j = 40; j <= 60; ++j) {
      costmap_->setCost(i, j, 128);
    }
  }

  geometry_msgs::msg::Point p1;
  p1.x = -1.0;
  p1.y = 1.0;
  geometry_msgs::msg::Point p2;
  p2.x = 1.0;
  p2.y = 1.0;
  geometry_msgs::msg::Point p3;
  p3.x = 1.0;
  p3.y = -1.0;
  geometry_msgs::msg::Point p4;
  p4.x = -1.0;
  p4.y = -1.0;

  nav2_costmap_2d::Footprint footprint = {p1, p2, p3, p4};

  // Convert raw costmap into a costmap ros object
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = *costmap_;

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(footprint, false /*use footprint*/, 0.0);

  EXPECT_FALSE(collision_checker.inCollision(50, 50, 0.0, false));
  float cost = collision_checker.getCost();
  EXPECT_NEAR(cost, 128.0, 0.001);

  EXPECT_TRUE(collision_checker.inCollision(50, 49, 0.0, false));
  float up_value = collision_checker.getCost();
  EXPECT_NEAR(up_value, 128.0, 0.001);  // center cost

  EXPECT_TRUE(collision_checker.inCollision(50, 52, 0.0, false));
  float down_value = collision_checker.getCost();
  EXPECT_NEAR(down_value, 128.0, 0.001);  // center cost

  EXPECT_TRUE(collision_checker.inCollision(11, 11, 0.0, false));
  float other_value = collision_checker.getCost();
  EXPECT_NEAR(other_value, 254.0, 0.001);  // center cost

  delete costmap_;
}

TEST(collision_footprint, test_point_and_line_cost)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testE");
  nav2_costmap_2d::Costmap2D * costmap_ = new nav2_costmap_2d::Costmap2D(
    100, 100, 0.10000, 0, 0.0, 128.0);

  costmap_->setCost(62, 50, 254);
  costmap_->setCost(39, 60, 254);

  geometry_msgs::msg::Point p1;
  p1.x = -1.0;
  p1.y = 1.0;
  geometry_msgs::msg::Point p2;
  p2.x = 1.0;
  p2.y = 1.0;
  geometry_msgs::msg::Point p3;
  p3.x = 1.0;
  p3.y = -1.0;
  geometry_msgs::msg::Point p4;
  p4.x = -1.0;
  p4.y = -1.0;

  nav2_costmap_2d::Footprint footprint = {p1, p2, p3, p4};

  // Convert raw costmap into a costmap ros object
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = *costmap_;

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(footprint, false /*use footprint*/, 0.0);

  EXPECT_FALSE(collision_checker.inCollision(50, 50, 0.0, false));
  float value = collision_checker.getCost();
  EXPECT_NEAR(value, 128.0, 0.001);

  EXPECT_TRUE(collision_checker.inCollision(49, 50, 0.0, false));
  float left_value = collision_checker.getCost();
  EXPECT_NEAR(left_value, 128.0, 0.001);  // center cost

  EXPECT_TRUE(collision_checker.inCollision(52, 50, 0.0, false));
  float right_value = collision_checker.getCost();
  EXPECT_NEAR(right_value, 128.0, 0.001);  // center cost

  EXPECT_TRUE(collision_checker.inCollision(39, 60, 0.0, false));
  float other_value = collision_checker.getCost();
  EXPECT_NEAR(other_value, 254.0, 0.001);  // center cost

  delete costmap_;
}

// The planner's continuous cell coordinates put cell i on [i, i + 1): the search starts from
// Costmap2D::worldToMapContinuous() and getWorldCoords() publishes origin + mx * resolution.
// The three tests below pin the collision check to that convention.

static nav2_costmap_2d::Footprint rectangle(double rear, double front, double half_width)
{
  geometry_msgs::msg::Point a, b, c, d;
  a.x = front; a.y = half_width;
  b.x = front; b.y = -half_width;
  c.x = rear; c.y = -half_width;
  d.x = rear; d.y = half_width;
  return {a, b, c, d};
}

TEST(collision_footprint, cost_is_read_at_the_cell_the_pose_is_in)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testCell");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);
  costmap->setCost(10, 10, INSCRIBED_INFLATED_OBSTACLE);

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(rectangle(-0.5, 0.5, 0.5), false /*use footprint*/, 100.0);

  // In cell (10, 10), past its middle: the inscribed cell is the pose's own
  EXPECT_TRUE(collision_checker.inCollision(10.7f, 10.2f, 0.0f, false));
  EXPECT_NEAR(collision_checker.getCost(), 253.0, 0.001);
  EXPECT_TRUE(collision_checker.inCollision(10.2f, 10.7f, 0.0f, false));
  EXPECT_NEAR(collision_checker.getCost(), 253.0, 0.001);

  // In cells (9, 10) and (10, 9), past their middle: free cells beside the inscribed one
  EXPECT_FALSE(collision_checker.inCollision(9.7f, 10.2f, 0.0f, false));
  EXPECT_NEAR(collision_checker.getCost(), 0.0, 0.001);
  EXPECT_FALSE(collision_checker.inCollision(10.2f, 9.7f, 0.0f, false));
  EXPECT_NEAR(collision_checker.getCost(), 0.0, 0.001);
}

TEST(collision_footprint, footprint_is_tested_at_the_continuous_pose)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testPose");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  // No skip threshold: the footprint is always tested
  collision_checker.setFootprint(rectangle(-0.12, 0.12, 0.03), false /*use footprint*/, 0.0);

  // Pose (1.09, 1.05) m: the front edge is at x = 1.21 m, in cell 12. From the middle of the
  // pose's cell (1.05 m) it would be at 1.17 m, in cell 11.
  costmap->setCost(12, 10, LETHAL_OBSTACLE);
  EXPECT_TRUE(collision_checker.inCollision(10.9f, 10.5f, 0.0f, false));
  // Pose (1.01, 1.05) m: the front edge is at x = 1.13 m, in cell 11, clear of the obstacle
  EXPECT_FALSE(collision_checker.inCollision(10.1f, 10.5f, 0.0f, false));
  costmap->setCost(12, 10, FREE_SPACE);

  // Pose (1.01, 1.05) m: the rear edge is at x = 0.89 m, in cell 8. From the middle of the
  // pose's cell it would be at 0.93 m, in cell 9.
  costmap->setCost(8, 10, LETHAL_OBSTACLE);
  EXPECT_TRUE(collision_checker.inCollision(10.1f, 10.5f, 0.0f, false));
  EXPECT_FALSE(collision_checker.inCollision(10.9f, 10.5f, 0.0f, false));
}

TEST(collision_footprint, footprint_uses_the_nearest_heading_bin)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testBin");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  auto costmap = costmap_ros->getCostmap();
  *costmap = nav2_costmap_2d::Costmap2D(100, 100, 0.1, 0, 0, 0);

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  // A 1 m pointer from the pose, 5 degree bins, no skip threshold
  collision_checker.setFootprint(rectangle(0.0, 1.0, 0.01), false /*use footprint*/, 0.0);

  // Bin 0.9 is 4.5 degrees. Nearest bin 1 (5 degrees) puts the tip at (2.046, 1.137) m, in
  // cell (20, 11). Bin 0 would put it at (2.05, 1.05) m, in cell (20, 10).
  costmap->setCost(20, 11, LETHAL_OBSTACLE);
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 10.5f, 0.9f, false));
  EXPECT_FALSE(collision_checker.inCollision(10.5f, 10.5f, 0.4f, false));
  costmap->setCost(20, 11, FREE_SPACE);

  // Bin 71.6 is 358 degrees. Nearest is bin 72, which is bin 0: the tip is in cell (20, 10).
  // Bin 71 (355 degrees) would put it in cell (20, 9).
  costmap->setCost(20, 10, LETHAL_OBSTACLE);
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 10.5f, 71.6f, false));
  EXPECT_FALSE(collision_checker.inCollision(10.5f, 10.5f, 71.4f, false));
}

TEST(collision_footprint, skip_threshold_covers_cell_quantisation)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testSkip");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "skip_map", "", "skip_map", true);
  costmap_ros->set_parameter(
    rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap_ros->declare_parameter(
    "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.37);
  costmap_ros->declare_parameter("inflation_layer.cost_scaling_factor", 6.0);
  costmap_ros->set_parameter(
    rclcpp::Parameter(
      "footprint",
      std::string("[[0.276,0.135],[0.276,-0.135],[-0.050,-0.135],[-0.050,0.135]]")));
  costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", 0.02));
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    nav2_util::CallbackReturn::SUCCESS);
  costmap_ros->pause();
  const double resolution = 0.02;
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, resolution, 0.0, 0.0);
  auto costmap = costmap_ros->getCostmap();

  // One lethal cell, inflated the way the inflation layer does it: by the distance between
  // cell centres.
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  ASSERT_NE(inflation, nullptr);
  const unsigned int pose_cell_x = 40, pose_cell_y = 40;
  const unsigned int lethal_x = pose_cell_x + 15, lethal_y = pose_cell_y + 8;
  for (unsigned int x = 0; x != 100; x++) {
    for (unsigned int y = 0; y != 100; y++) {
      const double cells = std::hypot(
        static_cast<double>(x) - lethal_x, static_cast<double>(y) - lethal_y);
      costmap->setCost(
        x, y, cells * resolution <= inflation->getInflationRadius() ?
        inflation->computeCost(cells) : FREE_SPACE);
    }
  }
  ASSERT_EQ(costmap->getCost(lethal_x, lethal_y), LETHAL_OBSTACLE);

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(
    costmap_ros->getRobotFootprint(), false /*use footprint*/,
    nav2_smac_planner::findCircumscribedCost(costmap_ros));

  // The padded front-left corner is 0.296 m ahead and 0.155 m left of the pose: 14.8 and
  // 7.75 cells. From (40.45, 40.45) it lies at (55.25, 48.20), 5 mm and 4 mm inside the lethal
  // cell. The pose's own cell is 17 cells from the lethal one, centre to centre, which is
  // farther than the 16.7 cell circumscribed radius.
  const double circumscribed = costmap_ros->getLayeredCostmap()->getCircumscribedRadius();
  ASSERT_GT(17.0, circumscribed / resolution);
  ASSERT_LT(costmap->getCost(pose_cell_x, pose_cell_y), inflation->computeCost(
      circumscribed / resolution));
  EXPECT_TRUE(collision_checker.inCollision(40.45f, 40.45f, 0.0f, false));

  // The threshold is the cost sqrt(2) cells outside the circumscribed radius, no less: a pose
  // anywhere in its cell and an obstacle point anywhere in its cell are each up to half a
  // cell diagonal from their cell centres.
  const float threshold = nav2_smac_planner::findCircumscribedCost(costmap_ros);
  EXPECT_FLOAT_EQ(
    threshold, static_cast<float>(inflation->computeCost(
      circumscribed / resolution + std::sqrt(2.0))));

  // The footprint test is still skipped where the cell's cost is below the threshold: a
  // lethal cell written under the footprint without its inflation goes unseen there.
  costmap->setCost(25, 70, LETHAL_OBSTACLE);  // on the front edge, 14.8 cells ahead of 10.5
  ASSERT_LT(static_cast<float>(costmap->getCost(10, 70)), threshold);
  EXPECT_FALSE(collision_checker.inCollision(10.5f, 70.5f, 0.0f, false));
  collision_checker.setFootprint(costmap_ros->getRobotFootprint(), false, 0.0);
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 70.5f, 0.0f, false));

  // An inflation radius that reaches the circumscribed radius but not the cell margin cannot
  // give a threshold: every pose gets the footprint test (threshold 0).
  ASSERT_GT(0.37, circumscribed + std::sqrt(2.0) * resolution);
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);
  ASSERT_LT(0.37, circumscribed + std::sqrt(2.0) * 0.05);
  ASSERT_GT(0.37, circumscribed);
  EXPECT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros), 0.0f);
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

TEST(collision_footprint, footprint_placement_uses_both_axes_and_the_map_origin)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testPlacement");
  // 2 cm cells, origin away from zero
  nav2_costmap_2d::Costmap2D * costmap = new nav2_costmap_2d::Costmap2D(
    100, 100, 0.02, -3.0, 7.0, 0);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  {
    auto costmap_ros_mutable = costmap_ros->getCostmap();
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap_ros_mutable->getMutex()));
    *costmap_ros_mutable = *costmap;
  }
  delete costmap;
  // Left edge 0.105 m from the pose: 5.25 cells. A lethal cell 5 rows up, a little ahead.
  costmap_ros->getCostmap()->setCost(52, 55, LETHAL_OBSTACLE);
  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(rectangle(0.02, 0.10, 0.105), false, 0.0);

  // From y 50.05 the left edge is at 55.30 and from 49.80 at 55.05, both inside row 55; from
  // 49.70 it is at 54.95, short of it. Placed at the middle of the pose's cell the first
  // would read 55.75 and the other two 54.75.
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.05f, 0.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 49.80f, 0.0f, false));
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 49.70f, 0.0f, false));
  // Same pose row, mirrored: the right edge reaches down 5.25 cells
  costmap_ros->getCostmap()->setCost(52, 55, FREE_SPACE);
  costmap_ros->getCostmap()->setCost(52, 44, LETHAL_OBSTACLE);
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.20f, 0.0f, false));
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.30f, 0.0f, false));
}

TEST(collision_footprint, heading_bins_wrap_and_an_empty_footprint_is_not_indexed)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testWrap");
  nav2_costmap_2d::Costmap2D * costmap = new nav2_costmap_2d::Costmap2D(
    100, 100, 0.02, 0.0, 0.0, 0);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  {
    auto costmap_ros_mutable = costmap_ros->getCostmap();
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap_ros_mutable->getMutex()));
    *costmap_ros_mutable = *costmap;
  }
  delete costmap;
  // Straight below the pose, 9 cells: reached only by a footprint heading -90 degrees
  costmap_ros->getCostmap()->setCost(50, 41, LETHAL_OBSTACLE);
  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  // A sliver: the footprint test walks the outline only
  collision_checker.setFootprint(rectangle(0.02, 0.20, 0.005), false, 0.0);

  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 54.0f, false));   // 270 degrees
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, -18.0f, false));  // the same heading
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 126.0f, false));  // and once round
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, -1.0f, false));  // bin 71: -5 degrees
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, 0.0f, false));

  // No footprint set: the pose's own cell decides, nothing is indexed
  nav2_smac_planner::GridCollisionChecker empty(costmap_ros, 72, node);
  empty.setFootprint(nav2_costmap_2d::Footprint{}, false, 0.0);
  EXPECT_FALSE(empty.inCollision(50.5f, 50.5f, 0.0f, false));
  EXPECT_TRUE(empty.inCollision(50.5f, 41.5f, 0.0f, false));
  costmap_ros->getCostmap()->setCost(60, 60, nav2_costmap_2d::NO_INFORMATION);
  EXPECT_TRUE(empty.inCollision(60.5f, 60.5f, 0.0f, false));
  EXPECT_FALSE(empty.inCollision(60.5f, 60.5f, 0.0f, true));
}
