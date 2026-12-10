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
#include <chrono>
#include <cmath>
#include <thread>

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

// Costmap2DROS runs its callbacks on a thread of its own, and nav2_util::NodeThread stops that
// thread with cancel() then join(). A cancel() that lands before the thread has entered spin()
// is lost and the join never returns. These tests configure a costmap and are done with it
// within a few milliseconds, so give the thread time to be spinning before cleaning up.
static void cleanUp(std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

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
  // Cell 9 is the last one and covers [9, 10): a pose in its upper half is on the map
  EXPECT_FALSE(collision_checker.inCollision(9.6f, 5.0f, 0.0f, false));
  EXPECT_FLOAT_EQ(collision_checker.getCost(), 0.0f);
  EXPECT_FALSE(collision_checker.inCollision(5.0f, 9.99f, 0.0f, false));
  EXPECT_FLOAT_EQ(collision_checker.getCost(), 0.0f);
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
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.38);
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

  // The threshold is the cost sqrt(2) + 0.5 cells outside the circumscribed radius, no less:
  // a pose anywhere in its cell and an obstacle point anywhere in its cell are each up to
  // half a cell diagonal from their cell centres, and the outline walk strays half a cell.
  const float threshold = nav2_smac_planner::findCircumscribedCost(costmap_ros);
  EXPECT_FLOAT_EQ(
    threshold, static_cast<float>(inflation->computeCost(
      circumscribed / resolution + std::sqrt(2.0) + 0.5)));

  // The footprint test is still skipped where the cell's cost is below the threshold: a
  // lethal cell written under the footprint without its inflation goes unseen there.
  costmap->setCost(25, 70, LETHAL_OBSTACLE);  // on the front edge, 14.8 cells ahead of 10.5
  ASSERT_LT(static_cast<float>(costmap->getCost(10, 70)), threshold);
  EXPECT_FALSE(collision_checker.inCollision(10.5f, 70.5f, 0.0f, false));
  collision_checker.setFootprint(costmap_ros->getRobotFootprint(), false, 0.0);
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 70.5f, 0.0f, false));

  // An inflation radius that reaches the circumscribed radius but not the cell margin cannot
  // give a threshold: every pose gets the footprint test (threshold 0).
  ASSERT_GT(0.38, circumscribed + (std::sqrt(2.0) + 0.5) * resolution);
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);
  ASSERT_LT(0.38, circumscribed + std::sqrt(2.0) * 0.05);
  ASSERT_GT(0.38, circumscribed);
  EXPECT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros), 0.0f);
  // At 3 cm cells it reaches sqrt(2) cells past the circumscribed radius but not
  // sqrt(2) + 0.5: a threshold taken that far out is one that cells beyond the inflation
  // (cost 0) would pass.
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, 0.03, 0.0, 0.0);
  ASSERT_GT(0.38, circumscribed + std::sqrt(2.0) * 0.03);
  ASSERT_LT(0.38, circumscribed + (std::sqrt(2.0) + 0.5) * 0.03);
  EXPECT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros), 0.0f);
  cleanUp(costmap_ros);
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

  // The same along x: a front edge 0.105 m (5.25 cells) ahead and a lethal cell in column 55.
  // From x 50.05 the edge is at 55.30 and from 49.80 at 55.05, both in column 55; from 49.70
  // it is at 54.95. Placed at the middle of the pose's cell the second would read 54.75.
  costmap_ros->getCostmap()->setCost(52, 44, FREE_SPACE);
  costmap_ros->getCostmap()->setCost(55, 50, LETHAL_OBSTACLE);
  collision_checker.setFootprint(rectangle(0.02, 0.105, 0.02), false, 0.0);
  EXPECT_TRUE(collision_checker.inCollision(50.05f, 50.5f, 0.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(49.80f, 50.5f, 0.0f, false));
  EXPECT_FALSE(collision_checker.inCollision(49.70f, 50.5f, 0.0f, false));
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

  // A footprint taken away again behaves like one never set
  collision_checker.setFootprint(nav2_costmap_2d::Footprint{}, false, 0.0);
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, 54.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 41.5f, 0.0f, false));
}

TEST(collision_footprint, any_heading_maps_to_one_bin_and_a_heading_that_is_no_number_collides)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testHeading");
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
  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  // A sliver 10 cells long
  collision_checker.setFootprint(rectangle(0.02, 0.20, 0.005), false, 0.0);

  // Straight ahead, at the sliver's tip: reached at bin 0, missed at bin 71 (-5 degrees)
  costmap_ros->getCostmap()->setCost(60, 50, LETHAL_OBSTACLE);
  ASSERT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 0.0f, false));
  ASSERT_FALSE(collision_checker.inCollision(50.5f, 50.5f, 71.0f, false));
  // -2.5 degrees is one heading whether it is written -0.5 or 71.5: both round to bin 0
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, -0.5f, false));
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 71.5f, false));
  // just past the half: bin 71 either way
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, -0.6f, false));
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, 71.4f, false));

  // A heading far outside the range of int: 2^31 bins is bin 56 (280 degrees), not bin 16
  costmap_ros->getCostmap()->setCost(60, 50, FREE_SPACE);
  costmap_ros->getCostmap()->setCost(52, 41, LETHAL_OBSTACLE);
  ASSERT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 56.0f, false));
  ASSERT_FALSE(collision_checker.inCollision(50.5f, 50.5f, 16.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(50.5f, 50.5f, 2147483648.0f, false));
  // and -2^31 bins is bin 16 (72 - 56)
  EXPECT_FALSE(collision_checker.inCollision(50.5f, 50.5f, -2147483648.0f, false));

  // Not a number, or infinite: no footprint can be placed, so the pose is refused
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 10.5f, nan, false));
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 10.5f, inf, false));
  EXPECT_TRUE(collision_checker.inCollision(10.5f, 10.5f, -inf, true));
  EXPECT_FALSE(collision_checker.inCollision(10.5f, 10.5f, 0.0f, false));
}

// A costmap with an inflation layer and 2 cm cells; by default the 27 cm wide footprint with
// 2 cm padding
static std::shared_ptr<nav2_costmap_2d::Costmap2DROS> inflatedCostmap(
  const std::string & name,
  const std::string & footprint =
  "[[0.276,0.135],[0.276,-0.135],[-0.050,-0.135],[-0.050,0.135]]",
  double padding = 0.02, double inflation_radius = 0.38, double cost_scaling = 6.0)
{
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(name, "", name, true);
  costmap_ros->set_parameter(
    rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap_ros->declare_parameter(
    "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", inflation_radius);
  costmap_ros->declare_parameter("inflation_layer.cost_scaling_factor", cost_scaling);
  costmap_ros->set_parameter(rclcpp::Parameter("footprint", footprint));
  costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", padding));
  EXPECT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    nav2_util::CallbackReturn::SUCCESS);
  costmap_ros->pause();
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, 0.02, 0.0, 0.0);
  return costmap_ros;
}

// One lethal cell and its inflation, the way the inflation layer writes it
static void paintLethalCell(
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
  unsigned int lethal_x, unsigned int lethal_y)
{
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  auto costmap = costmap_ros->getCostmap();
  for (unsigned int x = 0; x != costmap->getSizeInCellsX(); x++) {
    for (unsigned int y = 0; y != costmap->getSizeInCellsY(); y++) {
      const double cells = std::hypot(
        static_cast<double>(x) - lethal_x, static_cast<double>(y) - lethal_y);
      costmap->setCost(
        x, y, cells * costmap->getResolution() <= inflation->getInflationRadius() ?
        inflation->computeCost(cells) : FREE_SPACE);
    }
  }
}

TEST(collision_footprint, skip_margin_is_needed_in_full_at_a_cell_corner)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testWitness");
  auto costmap_ros = inflatedCostmap("witness_map");
  auto costmap = costmap_ros->getCostmap();
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  ASSERT_NE(inflation, nullptr);
  const double cells_to_corner =
    costmap_ros->getLayeredCostmap()->getCircumscribedRadius() / costmap->getResolution();

  // The pose in the far corner of cell (40, 40), heading 5 degrees, and a lethal cell at
  // (55, 50): 18.03 cells between the cell centres, 1.3 cells more than the circumscribed
  // radius, and the front-left corner of the footprint is inside the lethal cell.
  paintLethalCell(costmap_ros, 55, 50);
  const float threshold = nav2_smac_planner::findCircumscribedCost(costmap_ros);
  const float pose_cell_cost = costmap->getCost(40, 40);
  ASSERT_GE(pose_cell_cost, threshold);
  // A margin of one cell would already skip this pose
  ASSERT_LT(pose_cell_cost, static_cast<float>(inflation->computeCost(cells_to_corner + 1.0)));

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(costmap_ros->getRobotFootprint(), false, threshold);
  EXPECT_TRUE(collision_checker.inCollision(40.99f, 40.99f, 1.0f, false));
  cleanUp(costmap_ros);
}

TEST(collision_footprint, skip_margin_covers_the_cells_the_outline_walk_passes_through)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testWalk");
  // A footprint with a short chamfer at its rear right corner, on the circumscribed circle
  auto costmap_ros = inflatedCostmap(
    "walk_map",
    "[[0.30,0.26],[0.30,-0.26],[-0.4601,-0.2601],[-0.4801,-0.2201],[-0.46,0.26]]",
    0.0, 0.60, 3.0);
  auto costmap = costmap_ros->getCostmap();
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  ASSERT_NE(inflation, nullptr);
  const double cells_to_corner =
    costmap_ros->getLayeredCostmap()->getCircumscribedRadius() / costmap->getResolution();

  // From (50.0, 50.0) the chamfer's ends are in cells (26, 36) and (25, 38). The line walked
  // between them passes through (25, 37), which the chamfer itself stays clear of, 28.18
  // cells from the pose's cell: more than sqrt(2) cells past the circumscribed radius.
  paintLethalCell(costmap_ros, 25, 37);
  ASSERT_GT(std::hypot(25.0, 13.0), cells_to_corner + std::sqrt(2.0));
  ASSERT_LT(std::hypot(25.0, 13.0), cells_to_corner + std::sqrt(2.0) + 0.5);
  ASSERT_LT(
    costmap->getCost(50, 50), inflation->computeCost(cells_to_corner + std::sqrt(2.0)));

  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setFootprint(costmap_ros->getRobotFootprint(), false, 0.0);
  ASSERT_TRUE(collision_checker.inCollision(50.0f, 50.0f, 0.0f, false));   // the footprint test
  // and the threshold does not skip it
  collision_checker.setFootprint(
    costmap_ros->getRobotFootprint(), false,
    nav2_smac_planner::findCircumscribedCost(costmap_ros));
  EXPECT_TRUE(collision_checker.inCollision(50.0f, 50.0f, 0.0f, false));
  cleanUp(costmap_ros);
}

TEST(collision_footprint, skip_margin_follows_the_downsampled_search_grid)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("testDownsampled");
  auto costmap_ros = inflatedCostmap("downsampled_map");
  auto costmap = costmap_ros->getCostmap();
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  ASSERT_NE(inflation, nullptr);
  const double circumscribed = costmap_ros->getLayeredCostmap()->getCircumscribedRadius();

  // The planner searching a grid of 4 cm cells, each holding the highest cost of its four
  // 2 cm cells. One lethal 2 cm cell at (41, 31) makes the whole 4 cm cell (20, 15) lethal.
  paintLethalCell(costmap_ros, 41, 31);
  nav2_costmap_2d::Costmap2D coarse(50, 50, 0.04, 0.0, 0.0, 0);
  for (unsigned int x = 0; x != 50; x++) {
    for (unsigned int y = 0; y != 50; y++) {
      unsigned char highest = 0;
      for (unsigned int i = 0; i != 2; i++) {
        for (unsigned int j = 0; j != 2; j++) {
          highest = std::max(highest, costmap->getCost(2 * x + i, 2 * y + j));
        }
      }
      coarse.setCost(x, y, highest);
    }
  }
  ASSERT_EQ(coarse.getCost(20, 15), LETHAL_OBSTACLE);

  // The margin is sqrt(2) + 0.5 cells of the searched grid: at 4 cm the 0.38 m inflation
  // radius no longer reaches it and there is no threshold. A search resolution finer than
  // the costmap's own is the costmap's.
  const float fine_threshold = nav2_smac_planner::findCircumscribedCost(costmap_ros);
  ASSERT_GT(fine_threshold, 0.0f);
  ASSERT_LT(0.38, circumscribed + std::sqrt(2.0) * 0.04);
  EXPECT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros, 0.04), 0.0);
  EXPECT_FLOAT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros, 0.01), fine_threshold);
  EXPECT_FLOAT_EQ(nav2_smac_planner::findCircumscribedCost(costmap_ros, 0.02), fine_threshold);

  // Pose (12.98, 10.98) on the coarse grid, heading 5 degrees: the front-left corner is in
  // the lethal coarse cell, and the pose's coarse cell costs less than the 2 cm threshold.
  nav2_smac_planner::GridCollisionChecker collision_checker(costmap_ros, 72, node);
  collision_checker.setCostmap(&coarse);
  ASSERT_LT(static_cast<float>(coarse.getCost(12, 10)), fine_threshold);
  collision_checker.setFootprint(costmap_ros->getRobotFootprint(), false, fine_threshold);
  // (the 2 cm margin misses it)
  ASSERT_FALSE(collision_checker.inCollision(12.98f, 10.98f, 1.0f, false));
  collision_checker.setFootprint(
    costmap_ros->getRobotFootprint(), false,
    nav2_smac_planner::findCircumscribedCost(costmap_ros, coarse.getResolution()));
  EXPECT_TRUE(collision_checker.inCollision(12.98f, 10.98f, 1.0f, false));

  // A coarse grid of 6 cm cells over the 2 m map has 34 columns and rows, the last reaching
  // 4 cm past the map: a pose there is off the map
  nav2_costmap_2d::Costmap2D ragged(34, 34, 0.06, 0.0, 0.0, 0);
  collision_checker.setCostmap(&ragged);
  collision_checker.setFootprint(nav2_costmap_2d::Footprint{}, true /*radius*/, 0.0);
  EXPECT_FALSE(collision_checker.inCollision(33.2f, 5.0f, 0.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(33.5f, 5.0f, 0.0f, false));
  EXPECT_FALSE(collision_checker.inCollision(5.0f, 33.2f, 0.0f, false));
  EXPECT_TRUE(collision_checker.inCollision(5.0f, 33.5f, 0.0f, false));

  // With an inflation radius that reaches the coarse margin the threshold is the cost that
  // far out
  costmap_ros->getLayeredCostmap()->resizeMap(100, 100, 0.005, 0.0, 0.0);
  ASSERT_GT(0.38, circumscribed + (std::sqrt(2.0) + 0.5) * 0.02);
  EXPECT_FLOAT_EQ(
    nav2_smac_planner::findCircumscribedCost(costmap_ros, 0.02),
    static_cast<float>(inflation->computeCost(
      (circumscribed + (std::sqrt(2.0) + 0.5) * 0.02) / 0.005)));
  cleanUp(costmap_ros);
}
