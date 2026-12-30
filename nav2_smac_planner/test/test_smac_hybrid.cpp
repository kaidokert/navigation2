// Copyright (c) 2020, Samsung Research America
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
// limitations under the License. Reserved.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <thread>
#include <functional>
#include <future>
#include <mutex>
#include <ostream>
#include <regex>
#include <limits>
#include <tuple>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_costmap_2d/costmap_subscriber.hpp"
#include "nav2_costmap_2d/inflation_layer.hpp"
#include "nav2_smac_planner/utils.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "tf2/utils.h"
#include "nav2_smac_planner/distance_heuristic_cache.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/a_star.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/smac_planner_hybrid.hpp"
#include "nav2_smac_planner/smac_planner_2d.hpp"
#include "nav2_core/planner_exceptions.hpp"
#include "fail_stop_logger.hpp"

class RclCppFixture
{
public:
  RclCppFixture() {rclcpp::init(0, nullptr);}
  ~RclCppFixture() {rclcpp::shutdown();}
};
RclCppFixture g_rclcppfixture;

// The planner with its collision checker's footprint-test skip threshold in view
class ThresholdPlanner : public nav2_smac_planner::SmacPlannerHybrid
{
public:
  float threshold() const {return _collision_checker.getPossibleCollisionCost();}
  void dropThreshold()
  {
    _collision_checker.setFootprint(_costmap_ros->getRobotFootprint(), false, 0.0);
  }
};

TEST(SmacTest, footprint_skip_threshold_follows_the_searched_grid)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacThresholdTest");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "threshold_costmap", "", "threshold_costmap", true);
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
  costmap_ros->getLayeredCostmap()->resizeMap(200, 200, 0.01, 0.0, 0.0);

  node->declare_parameter("test.downsample_costmap", true);
  node->declare_parameter("test.downsampling_factor", 2);
  node->declare_parameter("test.minimum_turning_radius", 0.5);
  node->declare_parameter("test.lookup_table_size", 1.0);
  node->declare_parameter("test.smooth_path", false);

  // 1 cm cells searched as 2 cm cells: the margin is in 2 cm cells
  const float fine = nav2_smac_planner::findCircumscribedCost(costmap_ros);
  const float coarse = nav2_smac_planner::findCircumscribedCost(costmap_ros, 0.02);
  ASSERT_GT(coarse, 0.0f);
  ASSERT_LT(coarse, fine);

  auto planner = std::make_unique<ThresholdPlanner>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();
  EXPECT_FLOAT_EQ(planner->threshold(), coarse);   // set at configure

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.5;
  start.pose.position.y = 1.0;
  start.pose.orientation.w = 1.0;
  goal = start;
  goal.pose.position.x = 1.5;
  auto no_cancel = []() {return false;};
  planner->dropThreshold();
  try {
    planner->createPlan(start, goal, no_cancel);
  } catch (const std::exception &) {
  }
  EXPECT_FLOAT_EQ(planner->threshold(), coarse);   // set again for every plan

  planner->dropThreshold();
  ASSERT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.angle_quantization_bins", 64)}).successful);
  EXPECT_FLOAT_EQ(planner->threshold(), coarse);   // and when the checker is rebuilt

  planner->dropThreshold();
  ASSERT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.downsample_costmap", false),
        rclcpp::Parameter("test.angle_quantization_bins", 72)}).successful);
  EXPECT_FLOAT_EQ(planner->threshold(), fine);

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

class ClearancePlanner : public nav2_smac_planner::SmacPlannerHybrid
{
public:
  bool option() const {return _search_info.footprint_clearance_cost;}
  bool active() const {return _collision_checker.footprintClearanceCostActive();}
};

struct ClearanceRun
{
  double off;
  double on;
  bool differ;
  bool repeat_equal;
};

// A course past a block's corner through SmacPlannerHybrid::createPlan, option on (set at
// configure), then off, then on again. Returns the smallest outline clearance to the block
// (distance from the densely sampled padded outline to the block cells' squares) of the off
// and on plans. The block is lethal with its inflation, or unknown with allow_unknown false.
ClearanceRun planPastBlock(const std::string & name, bool downsample, bool unknown_block)
{
  const double res = 0.02;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(name);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    name + "_costmap", "", name + "_costmap", true);
  costmap_ros->set_parameter(
    rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap_ros->declare_parameter(
    "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.38);
  costmap_ros->declare_parameter("inflation_layer.cost_scaling_factor", 2.5);
  costmap_ros->set_parameter(
    rclcpp::Parameter(
      "footprint",
      std::string("[[0.276,0.151],[0.276,-0.151],[-0.050,-0.151],[-0.050,0.151]]")));
  costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", 0.02));
  EXPECT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    nav2_util::CallbackReturn::SUCCESS);
  costmap_ros->pause();
  costmap_ros->getLayeredCostmap()->resizeMap(160, 100, res, 0.0, 0.0);
  auto * costmap = costmap_ros->getCostmap();
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  const unsigned int x0 = 70, x1 = 90, y0 = 40, y1 = 70;
  for (unsigned int x = 0; x != 160; x++) {
    for (unsigned int y = 0; y != 100; y++) {
      const double dx = x < x0 ? x0 - x : (x > x1 ? x - x1 : 0.0);
      const double dy = y < y0 ? y0 - y : (y > y1 ? y - y1 : 0.0);
      const double cells = std::hypot(dx, dy);
      unsigned char cost = nav2_costmap_2d::FREE_SPACE;
      if (cells == 0.0) {
        cost = unknown_block ? nav2_costmap_2d::NO_INFORMATION : nav2_costmap_2d::LETHAL_OBSTACLE;
      } else if (!unknown_block && cells * res <= inflation->getInflationRadius()) {
        cost = inflation->computeCost(cells);
      }
      costmap->setCost(x, y, cost);
    }
  }

  node->declare_parameter("test.footprint_clearance_cost", true);
  node->declare_parameter("test.allow_unknown", !unknown_block);
  node->declare_parameter("test.downsample_costmap", downsample);
  node->declare_parameter("test.downsampling_factor", 2);
  node->declare_parameter("test.motion_model_for_search", std::string("DUBIN"));
  node->declare_parameter("test.minimum_turning_radius", 0.4);
  node->declare_parameter("test.analytic_expansion_max_length", 0.2);
  node->declare_parameter("test.cost_penalty", 2.0);
  node->declare_parameter("test.non_straight_penalty", 1.05);
  node->declare_parameter("test.change_penalty", 0.0);
  node->declare_parameter("test.lookup_table_size", 5.0);
  node->declare_parameter("test.smooth_path", false);

  auto planner = std::make_unique<ClearancePlanner>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 15.5 * res;
  start.pose.position.y = 30.5 * res;
  start.pose.orientation.w = 1.0;
  goal = start;
  goal.pose.position.x = 135.5 * res;
  auto no_cancel = []() {return false;};

  const auto footprint = costmap_ros->getRobotFootprint();
  auto clearance = [&](const nav_msgs::msg::Path & plan) {
      double best = std::numeric_limits<double>::infinity();
      for (const auto & pose : plan.poses) {
        const double yaw = tf2::getYaw(pose.pose.orientation);
        const double c = std::cos(yaw), s = std::sin(yaw);
        for (size_t i = 0; i != footprint.size(); i++) {
          const auto & a = footprint[i];
          const auto & b = footprint[(i + 1) % footprint.size()];
          for (int k = 0; k != 40; k++) {
            const double t = k / 40.0;
            const double px = a.x + t * (b.x - a.x), py = a.y + t * (b.y - a.y);
            const double wx = pose.pose.position.x + px * c - py * s;
            const double wy = pose.pose.position.y + px * s + py * c;
            const double dx = std::max({x0 * res - wx, 0.0, wx - (x1 + 1) * res});
            const double dy = std::max({y0 * res - wy, 0.0, wy - (y1 + 1) * res});
            best = std::min(best, std::hypot(dx, dy));
          }
        }
      }
      return best;
    };

  ClearanceRun run{};
  const auto plan_on = planner->createPlan(start, goal, no_cancel);
  EXPECT_TRUE(planner->active());
  EXPECT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.footprint_clearance_cost", false)}).successful);
  const auto plan_off = planner->createPlan(start, goal, no_cancel);
  EXPECT_FALSE(planner->active());
  EXPECT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.footprint_clearance_cost", true)}).successful);
  const auto plan_on_again = planner->createPlan(start, goal, no_cancel);

  run.off = clearance(plan_off);
  run.on = clearance(plan_on);
  run.differ = plan_on.poses.size() != plan_off.poses.size();
  for (size_t i = 0; !run.differ && i != plan_on.poses.size(); i++) {
    run.differ = !(plan_on.poses[i].pose == plan_off.poses[i].pose);
  }
  run.repeat_equal = plan_on_again.poses.size() == plan_on.poses.size();
  for (size_t i = 0; run.repeat_equal && i != plan_on.poses.size(); i++) {
    run.repeat_equal = plan_on_again.poses[i].pose == plan_on.poses[i].pose;
  }
  std::printf(
    "%s: outline clearance to the block off %.4f m, on %.4f m (%zu / %zu poses)\n",
    name.c_str(), run.off, run.on, plan_off.poses.size(), plan_on.poses.size());

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  return run;
}

// createPlan wiring: with the option on the plan past a block keeps more outline clearance
// than with it off; also on a downsampled grid, and with an unknown block that only counts
// when allow_unknown is false (the checker must get traverse_unknown = allow_unknown)
TEST(SmacTest, footprint_clearance_cost_changes_the_plan_through_create_plan)
{
  for (const auto & c : std::vector<std::tuple<std::string, bool, bool>>{
      {"clearance_full", false, false},
      {"clearance_downsampled", true, false},
      {"clearance_unknown", false, true}})
  {
    const auto run = planPastBlock(std::get<0>(c), std::get<1>(c), std::get<2>(c));
    EXPECT_TRUE(run.differ) << std::get<0>(c);
    EXPECT_GT(run.on, run.off + 0.02) << std::get<0>(c);
    EXPECT_TRUE(run.repeat_equal) << std::get<0>(c);
  }
}

// footprint_clearance_cost: declared false, carried to the collision checker on every plan,
// changed by the dynamic parameter callback; a plan after on and off again is today's plan
TEST(SmacTest, footprint_clearance_cost_is_off_by_default_and_dynamic)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacClearanceTest");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "clearance_costmap", "", "clearance_costmap", true);
  costmap_ros->set_parameter(
    rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap_ros->declare_parameter(
    "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
  costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.38);
  costmap_ros->declare_parameter("inflation_layer.cost_scaling_factor", 2.5);
  costmap_ros->set_parameter(
    rclcpp::Parameter(
      "footprint",
      std::string("[[0.276,0.151],[0.276,-0.151],[-0.050,-0.151],[-0.050,0.151]]")));
  costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", 0.02));
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    nav2_util::CallbackReturn::SUCCESS);
  costmap_ros->pause();
  costmap_ros->getLayeredCostmap()->resizeMap(150, 80, 0.02, 0.0, 0.0);
  // A wall along y = 0.91 m and its inflation, centre to centre as the layer writes it
  auto * costmap = costmap_ros->getCostmap();
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
  for (unsigned int x = 0; x != 150; x++) {
    for (unsigned int y = 0; y != 80; y++) {
      const double cells = std::abs(static_cast<double>(y) - 45.0);
      costmap->setCost(
        x, y, cells * 0.02 <= inflation->getInflationRadius() ?
        inflation->computeCost(cells) : nav2_costmap_2d::FREE_SPACE);
    }
  }

  node->declare_parameter("test.minimum_turning_radius", 0.4);
  node->declare_parameter("test.lookup_table_size", 5.0);
  node->declare_parameter("test.smooth_path", false);
  node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));

  auto planner = std::make_unique<ClearancePlanner>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();
  EXPECT_FALSE(node->get_parameter("test.footprint_clearance_cost").as_bool());
  EXPECT_FALSE(planner->option());

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.4;
  start.pose.position.y = 0.6;
  start.pose.orientation.w = 1.0;
  goal = start;
  goal.pose.position.x = 2.4;
  auto no_cancel = []() {return false;};

  const auto plan_today = planner->createPlan(start, goal, no_cancel);
  EXPECT_FALSE(planner->active());
  ASSERT_GE(plan_today.poses.size(), 2u);

  ASSERT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.footprint_clearance_cost", true)}).successful);
  EXPECT_TRUE(planner->option());
  const auto plan_on = planner->createPlan(start, goal, no_cancel);
  EXPECT_TRUE(planner->active());
  EXPECT_GE(plan_on.poses.size(), 2u);

  ASSERT_TRUE(
    node->set_parameters_atomically(
      {rclcpp::Parameter("test.footprint_clearance_cost", false)}).successful);
  EXPECT_FALSE(planner->option());
  const auto plan_off = planner->createPlan(start, goal, no_cancel);
  EXPECT_FALSE(planner->active());
  ASSERT_EQ(plan_off.poses.size(), plan_today.poses.size());
  for (size_t i = 0; i != plan_today.poses.size(); i++) {
    EXPECT_EQ(plan_off.poses[i].pose, plan_today.poses[i].pose);
  }

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

// SMAC smoke tests for plugin-level issues rather than algorithms
// (covered by more extensively testing in other files)
// System tests in nav2_system_tests will actually plan with this work

TEST(SmacTest, test_smac_se2)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeSE2 =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacSE2Test");
  nodeSE2->declare_parameter("test.debug_visualizations", rclcpp::ParameterValue(true));

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

  nodeSE2->declare_parameter("test.downsample_costmap", true);
  nodeSE2->set_parameter(rclcpp::Parameter("test.downsample_costmap", true));
  nodeSE2->declare_parameter("test.downsampling_factor", 2);
  nodeSE2->set_parameter(rclcpp::Parameter("test.downsampling_factor", 2));

  auto dummy_cancel_checker = []() {
      return false;
    };

  geometry_msgs::msg::PoseStamped start, goal;
  start.pose.position.x = 0.0;
  start.pose.position.y = 0.0;
  start.pose.orientation.w = 1.0;
  goal.pose.position.x = 1.0;
  goal.pose.position.y = 1.0;
  goal.pose.orientation.w = 1.0;
  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(nodeSE2, "test", nullptr, costmap_ros);
  planner->activate();

  try {
    planner->createPlan(start, goal, dummy_cancel_checker);
  } catch (...) {
  }

  // corner case where the start and goal are on the same cell
  goal.pose.position.x = 0.01;
  goal.pose.position.y = 0.01;

  nav_msgs::msg::Path plan = planner->createPlan(start, goal, dummy_cancel_checker);
  EXPECT_EQ(plan.poses.size(), 1);  // single point path

  planner->deactivate();
  planner->cleanup();

  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros.reset();
  nodeSE2.reset();
}

TEST(SmacTest, test_smac_se2_reconfigure)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeSE2 =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacSE2Test");

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(nodeSE2, "test", nullptr, costmap_ros);
  planner->activate();

  nodeSE2->declare_parameter("resolution", 0.05);

  auto rec_param = std::make_shared<rclcpp::AsyncParametersClient>(
    nodeSE2->get_node_base_interface(), nodeSE2->get_node_topics_interface(),
    nodeSE2->get_node_graph_interface(),
    nodeSE2->get_node_services_interface());

  auto results = rec_param->set_parameters_atomically(
    {rclcpp::Parameter("test.downsample_costmap", true),
      rclcpp::Parameter("test.downsampling_factor", 2),
      rclcpp::Parameter("test.angle_quantization_bins", 100),
      rclcpp::Parameter("test.allow_unknown", false),
      rclcpp::Parameter("test.max_iterations", -1),
      rclcpp::Parameter("test.minimum_turning_radius", 1.0),
      rclcpp::Parameter("test.cache_obstacle_heuristic", true),
      rclcpp::Parameter("test.reverse_penalty", 5.0),
      rclcpp::Parameter("test.change_penalty", 1.0),
      rclcpp::Parameter("test.non_straight_penalty", 2.0),
      rclcpp::Parameter("test.cost_penalty", 2.0),
      rclcpp::Parameter("test.tolerance", 0.2),
      rclcpp::Parameter("test.retrospective_penalty", 0.2),
      rclcpp::Parameter("test.analytic_expansion_ratio", 4.0),
      rclcpp::Parameter("test.max_planning_time", 10.0),
      rclcpp::Parameter("test.lookup_table_size", 30.0),
      rclcpp::Parameter("test.smooth_path", false),
      rclcpp::Parameter("test.analytic_expansion_max_length", 42.0),
      rclcpp::Parameter("test.max_on_approach_iterations", 42),
      rclcpp::Parameter("test.terminal_checking_interval", 42),
      rclcpp::Parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"))});

  rclcpp::spin_until_future_complete(
    nodeSE2->get_node_base_interface(),
    results);

  EXPECT_EQ(nodeSE2->get_parameter("test.downsample_costmap").as_bool(), true);
  EXPECT_EQ(nodeSE2->get_parameter("test.downsampling_factor").as_int(), 2);
  EXPECT_EQ(nodeSE2->get_parameter("test.angle_quantization_bins").as_int(), 100);
  EXPECT_EQ(nodeSE2->get_parameter("test.allow_unknown").as_bool(), false);
  EXPECT_EQ(nodeSE2->get_parameter("test.max_iterations").as_int(), -1);
  EXPECT_EQ(nodeSE2->get_parameter("test.minimum_turning_radius").as_double(), 1.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.cache_obstacle_heuristic").as_bool(), true);
  EXPECT_EQ(nodeSE2->get_parameter("test.reverse_penalty").as_double(), 5.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.change_penalty").as_double(), 1.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.non_straight_penalty").as_double(), 2.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.cost_penalty").as_double(), 2.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.retrospective_penalty").as_double(), 0.2);
  EXPECT_EQ(nodeSE2->get_parameter("test.tolerance").as_double(), 0.2);
  EXPECT_EQ(nodeSE2->get_parameter("test.analytic_expansion_ratio").as_double(), 4.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.smooth_path").as_bool(), false);
  EXPECT_EQ(nodeSE2->get_parameter("test.max_planning_time").as_double(), 10.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.lookup_table_size").as_double(), 30.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.analytic_expansion_max_length").as_double(), 42.0);
  EXPECT_EQ(nodeSE2->get_parameter("test.max_on_approach_iterations").as_int(), 42);
  EXPECT_EQ(nodeSE2->get_parameter("test.terminal_checking_interval").as_int(), 42);
  EXPECT_EQ(
    nodeSE2->get_parameter("test.motion_model_for_search").as_string(),
    std::string("REEDS_SHEPP"));

  auto results2 = rec_param->set_parameters_atomically(
    {rclcpp::Parameter("resolution", 0.2)});
  rclcpp::spin_until_future_complete(
    nodeSE2->get_node_base_interface(),
    results2);
  EXPECT_EQ(nodeSE2->get_parameter("resolution").as_double(), 0.2);
}

TEST(SmacTest, test_smac_m5_terminal_density)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeSE2 =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacM5DensityTest");

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

  // Configure an empty costmap covering fixture bounds:
  // resolution 0.05m, 200x200 cells (10m x 10m), origin (-5, -5)
  costmap_ros->getCostmap()->resizeMap(200, 200, 0.05, -5.0, -5.0);

  // Parameters mirroring nav2_params.yaml
  nodeSE2->declare_parameter("test.downsample_costmap", false);
  nodeSE2->set_parameter(rclcpp::Parameter("test.downsample_costmap", false));
  nodeSE2->declare_parameter("test.angle_quantization_bins", 72);
  nodeSE2->set_parameter(rclcpp::Parameter("test.angle_quantization_bins", 72));
  nodeSE2->declare_parameter("test.minimum_turning_radius", 0.5);
  nodeSE2->set_parameter(rclcpp::Parameter("test.minimum_turning_radius", 0.5));
  nodeSE2->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  nodeSE2->set_parameter(
    rclcpp::Parameter("test.motion_model_for_search", std::string("REEDS_SHEPP")));
  nodeSE2->declare_parameter("test.smooth_path", false);
  nodeSE2->set_parameter(rclcpp::Parameter("test.smooth_path", false));
  nodeSE2->declare_parameter("test.analytic_expansion_max_length", 3.0);
  nodeSE2->set_parameter(rclcpp::Parameter("test.analytic_expansion_max_length", 3.0));
  nodeSE2->declare_parameter("test.analytic_expansion_ratio", 2.0);
  nodeSE2->set_parameter(rclcpp::Parameter("test.analytic_expansion_ratio", 2.0));
  nodeSE2->declare_parameter("test.lookup_table_size", 10.0);
  nodeSE2->set_parameter(rclcpp::Parameter("test.lookup_table_size", 10.0));

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(nodeSE2, "test", nullptr, costmap_ros);
  planner->activate();

  auto dummy_cancel_checker = []() {
      return false;
    };

  // M5 fixture geometry from test_fixtures/smac_m5_terminal_stub.yaml
  // start: (-1.188, 0.843, 252.0 deg)
  // goal:  (-1.18,  0.90,  270.0 deg)
  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = -1.188;
  start.pose.position.y = 0.843;
  double start_yaw = 252.0 * M_PI / 180.0;
  start.pose.orientation.z = std::sin(start_yaw / 2.0);
  start.pose.orientation.w = std::cos(start_yaw / 2.0);

  goal.header.frame_id = "map";
  goal.pose.position.x = -1.18;
  goal.pose.position.y = 0.90;
  double goal_yaw = 270.0 * M_PI / 180.0;
  goal.pose.orientation.z = std::sin(goal_yaw / 2.0);
  goal.pose.orientation.w = std::cos(goal_yaw / 2.0);

  nav_msgs::msg::Path plan;
  EXPECT_NO_THROW(plan = planner->createPlan(start, goal, dummy_cancel_checker));

  // Assert path pose count >= 4
  EXPECT_GE(plan.poses.size(), 4u) << "Plan only produced " << plan.poses.size() << " poses.";

  auto ang_norm = [](double a) {
      return std::atan2(std::sin(a), std::cos(a));
    };

  const double R_min = 0.5;

  for (size_t i = 1; i < plan.poses.size(); ++i) {
    double dx = plan.poses[i].pose.position.x - plan.poses[i - 1].pose.position.x;
    double dy = plan.poses[i].pose.position.y - plan.poses[i - 1].pose.position.y;
    double step = std::hypot(dx, dy);
    double th0 = tf2::getYaw(plan.poses[i - 1].pose.orientation);
    double th1 = tf2::getYaw(plan.poses[i].pose.orientation);
    double dyaw = ang_norm(th1 - th0);
    double r_implied = (std::abs(dyaw) > 1e-9) ? (step / std::abs(dyaw)) : 999.0;
    if (step > 0.001) {
      EXPECT_GE(r_implied, 0.9 * R_min)
        << "Sub-feasible chord at step " << i << ": step=" << step
        << " m, dyaw=" << (dyaw * 180.0 / M_PI) << " deg, r_implied=" << r_implied
        << " m (must be >= " << (0.9 * R_min) << " m)";
    }
  }

  // Verify that direction reversals (cusps) are faithfully preserved
  size_t reversals = 0;
  for (size_t i = 2; i < plan.poses.size(); ++i) {
    double dx1 = plan.poses[i - 1].pose.position.x - plan.poses[i - 2].pose.position.x;
    double dy1 = plan.poses[i - 1].pose.position.y - plan.poses[i - 2].pose.position.y;
    double dx2 = plan.poses[i].pose.position.x - plan.poses[i - 1].pose.position.x;
    double dy2 = plan.poses[i].pose.position.y - plan.poses[i - 1].pose.position.y;
    if (dx1 * dx2 + dy1 * dy2 < 0.0) {
      ++reversals;
    }
  }
  EXPECT_GE(reversals, 1u) << "Plan should contain at least one direction reversal (cusp).";

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros.reset();
  nodeSE2.reset();
}

TEST(SmacTest, analytic_expansion_trace_is_buffered_complete_and_noninvasive)
{
  using json = nlohmann::json;
  auto traced_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacTraceTest");
  auto baseline_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacTraceBaselineTest");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("trace_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(200, 200, 0.05, -5.0, -5.0);

  traced_node->declare_parameter("test.publish_analytic_expansion_trace", true);
  traced_node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  traced_node->declare_parameter("test.minimum_turning_radius", 0.5);
  traced_node->declare_parameter("test.smooth_path", false);
  traced_node->declare_parameter("test.analytic_expansion_max_length", 3.0);
  traced_node->declare_parameter("test.analytic_expansion_ratio", 2.0);
  traced_node->declare_parameter("test.lookup_table_size", 10.0);
  baseline_node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  baseline_node->declare_parameter("test.minimum_turning_radius", 0.5);
  baseline_node->declare_parameter("test.smooth_path", false);
  baseline_node->declare_parameter("test.analytic_expansion_max_length", 3.0);
  baseline_node->declare_parameter("test.analytic_expansion_ratio", 2.0);
  baseline_node->declare_parameter("test.lookup_table_size", 10.0);

  auto traced_planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  auto baseline_planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  traced_planner->configure(traced_node, "test", nullptr, costmap_ros);
  baseline_planner->configure(baseline_node, "test", nullptr, costmap_ros);
  traced_planner->activate();
  baseline_planner->activate();

  auto subscriber_node = std::make_shared<rclcpp::Node>("smac_trace_test_subscriber");
  std::vector<std::string> batches;
  auto subscription = subscriber_node->create_subscription<std_msgs::msg::String>(
    "/analytic_expansion_trace", rclcpp::QoS(10),
    [&batches](std_msgs::msg::String::ConstSharedPtr message) {
      batches.push_back(message->data);
    });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(subscriber_node);
  for (int i = 0; i < 20; ++i) {
    executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  auto wait_for_batch = [&executor, &batches](size_t expected_count) {
      for (int i = 0; i < 100 && batches.size() < expected_count; ++i) {
        executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      return batches.size() >= expected_count;
    };
  auto make_pose = [](double x, double y, double yaw) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header.frame_id = "map";
      pose.pose.position.x = x;
      pose.pose.position.y = y;
      pose.pose.orientation.z = std::sin(yaw / 2.0);
      pose.pose.orientation.w = std::cos(yaw / 2.0);
      return pose;
    };
  const auto start = make_pose(-1.188, 0.843, 252.0 * M_PI / 180.0);
  const auto goal = make_pose(-1.18, 0.90, 270.0 * M_PI / 180.0);
  auto no_cancel = []() {return false;};

  const auto traced_plan = traced_planner->createPlan(start, goal, no_cancel);
  ASSERT_TRUE(wait_for_batch(1));
  const auto baseline_plan = baseline_planner->createPlan(start, goal, no_cancel);
  ASSERT_EQ(traced_plan.poses.size(), baseline_plan.poses.size());
  for (size_t i = 0; i < traced_plan.poses.size(); ++i) {
    EXPECT_DOUBLE_EQ(
      traced_plan.poses[i].pose.position.x, baseline_plan.poses[i].pose.position.x);
    EXPECT_DOUBLE_EQ(
      traced_plan.poses[i].pose.position.y, baseline_plan.poses[i].pose.position.y);
    EXPECT_DOUBLE_EQ(
      traced_plan.poses[i].pose.orientation.z, baseline_plan.poses[i].pose.orientation.z);
    EXPECT_DOUBLE_EQ(
      traced_plan.poses[i].pose.orientation.w, baseline_plan.poses[i].pose.orientation.w);
  }

  const json records = json::parse(batches[0]);
  ASSERT_TRUE(records.is_array());
  ASSERT_GE(records.size(), 3u);
  EXPECT_EQ(records.front()["event"], "plan_boundary");
  EXPECT_EQ(records.front()["result"], "started");
  EXPECT_EQ(records.back()["event"], "plan_boundary");
  EXPECT_EQ(records.back()["result"], "succeeded");
  const auto request_id = records.front()["request_id"];
  size_t candidate_count = 0;
  size_t selection_count = 0;
  std::vector<uint64_t> candidate_ids;
  std::vector<uint64_t> selection_ids;
  for (const auto & record : records) {
    EXPECT_EQ(record["request_id"], request_id);
    if (record["event"] == "candidate") {
      ++candidate_count;
      candidate_ids.push_back(record["attempt_id"].get<uint64_t>());
    } else if (record["event"] == "selection") {
      ++selection_count;
      selection_ids.push_back(record["attempt_id"].get<uint64_t>());
    }
  }
  EXPECT_EQ(candidate_count, records.back()["candidate_attempts"].get<size_t>());
  ASSERT_EQ(selection_count, 1u);
  EXPECT_NE(
    std::find(candidate_ids.begin(), candidate_ids.end(), selection_ids.front()),
    candidate_ids.end());

  auto same_cell_start = make_pose(0.0, 0.0, 0.0);
  auto same_cell_goal = make_pose(0.01, 0.01, 0.0);
  EXPECT_EQ(
    traced_planner->createPlan(same_cell_start, same_cell_goal, no_cancel).poses.size(),
    1u);
  ASSERT_TRUE(wait_for_batch(2));
  const json same_cell_records = json::parse(batches[1]);
  EXPECT_EQ(same_cell_records.front()["result"], "started");
  EXPECT_EQ(same_cell_records.back()["result"], "succeeded");
  EXPECT_EQ(same_cell_records.back()["candidate_attempts"], 0u);

  const auto rejected_atomic_update = traced_node->set_parameters_atomically({
    rclcpp::Parameter("test.tolerance", 0.12),
    rclcpp::Parameter("test.publish_analytic_expansion_trace", false)});
  EXPECT_FALSE(rejected_atomic_update.successful);
  EXPECT_DOUBLE_EQ(traced_node->get_parameter("test.tolerance").as_double(), 0.25);
  EXPECT_TRUE(traced_node->get_parameter("test.publish_analytic_expansion_trace").as_bool());

  EXPECT_THROW(
    traced_planner->createPlan(start, make_pose(20.0, 20.0, 0.0), no_cancel),
    nav2_core::GoalOutsideMapBounds);
  ASSERT_TRUE(wait_for_batch(3));
  const json out_of_map_records = json::parse(batches[2]);
  EXPECT_EQ(out_of_map_records.front()["result"], "started");
  EXPECT_EQ(out_of_map_records.back()["result"], "exception");
  EXPECT_EQ(out_of_map_records.back()["failure_reason"], "goal_outside_map");
  EXPECT_EQ(out_of_map_records.back()["candidate_attempts"], 0u);

  EXPECT_TRUE(traced_node->set_parameter(
      rclcpp::Parameter("test.tolerance", 0.0)).successful);
  unsigned int goal_x;
  unsigned int goal_y;
  ASSERT_TRUE(costmap_ros->getCostmap()->worldToMap(-1.18, 0.90, goal_x, goal_y));
  costmap_ros->getCostmap()->setCost(
    goal_x, goal_y, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_THROW(
    traced_planner->createPlan(start, goal, no_cancel), nav2_core::GoalOccupied);
  ASSERT_TRUE(wait_for_batch(4));
  const json failed_records = json::parse(batches[3]);
  EXPECT_EQ(failed_records.front()["result"], "started");
  EXPECT_EQ(failed_records.back()["result"], "failed");
  EXPECT_EQ(failed_records.back()["failure_reason"], "goal_occupied");

  traced_planner->deactivate();
  EXPECT_FALSE(traced_node->set_parameter(
      rclcpp::Parameter("test.publish_analytic_expansion_trace", false)).successful);
  EXPECT_TRUE(traced_node->get_parameter("test.publish_analytic_expansion_trace").as_bool());
  baseline_planner->deactivate();
  traced_planner->cleanup();
  baseline_planner->cleanup();
  traced_planner.reset();
  baseline_planner.reset();
  executor.remove_node(subscriber_node->get_node_base_interface());
  subscription.reset();
  subscriber_node.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
}

TEST(SmacTest, test_smac_costmap_mutation_throws)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeSE2 =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacMutationTest");

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

  // Set known initial dimensions and resolution (0.05m/cell, 100x100)
  costmap_ros->getCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);

  nodeSE2->declare_parameter("test.downsample_costmap", false);
  nodeSE2->set_parameter(rclcpp::Parameter("test.downsample_costmap", false));
  nodeSE2->declare_parameter("test.angle_quantization_bins", 72);
  nodeSE2->set_parameter(rclcpp::Parameter("test.angle_quantization_bins", 72));
  nodeSE2->declare_parameter("test.minimum_turning_radius", 0.5);
  nodeSE2->set_parameter(rclcpp::Parameter("test.minimum_turning_radius", 0.5));
  nodeSE2->declare_parameter("test.lookup_table_size", 4.0);
  nodeSE2->set_parameter(rclcpp::Parameter("test.lookup_table_size", 4.0));
  nodeSE2->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  nodeSE2->set_parameter(
    rclcpp::Parameter("test.motion_model_for_search", std::string("REEDS_SHEPP")));

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(nodeSE2, "test", nullptr, costmap_ros);
  planner->activate();

  auto dummy_cancel_checker = []() {
      return false;
    };

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.5;
  start.pose.position.y = 0.5;
  start.pose.orientation.w = 1.0;
  goal.header.frame_id = "map";
  goal.pose.position.x = 1.0;
  goal.pose.position.y = 1.0;
  goal.pose.orientation.w = 1.0;

  // Case 1: Resolution mutated (simulating StaticLayer receiving map with different resolution)
  costmap_ros->getCostmap()->resizeMap(100, 100, 0.02, 0.0, 0.0);

  try {
    planner->createPlan(start, goal, dummy_cancel_checker);
    FAIL() <<
      "Expected nav2_core::PlannerException when costmap resolution mutated, but nothing thrown.";
  } catch (const nav2_core::PlannerException & ex) {
    std::string msg = ex.what();
    EXPECT_NE(msg.find("resolution"), std::string::npos)
      << "Exception message did not mention 'resolution': " << msg;
  } catch (const std::exception & ex) {
    FAIL() << "Expected nav2_core::PlannerException, but caught other: " << ex.what();
  }

  // Case 2: Mutate size_x/size_y while resolution matches original (A* adapts, does NOT throw)
  costmap_ros->getCostmap()->resizeMap(200, 150, 0.05, 0.0, 0.0);
  EXPECT_NO_THROW({
    planner->createPlan(start, goal, dummy_cancel_checker);
  });

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros.reset();
  nodeSE2.reset();
}

// A death test's stderr against an ECMAScript regex, with a check of its captures
class StderrMatches : public testing::MatcherInterface<const std::string &>
{
public:
  using Check = std::function<bool(const std::smatch &)>;
  StderrMatches(const std::string & pattern, Check check)
  : pattern_(pattern), check_(check) {}

  bool MatchAndExplain(
    const std::string & text, testing::MatchResultListener * listener) const override
  {
    std::smatch match;
    if (!std::regex_search(text, match, std::regex(pattern_))) {
      *listener << "which has no match for: " << pattern_;
      return false;
    }
    if (!check_(match)) {
      *listener << "whose captured values fail the check: " << match[0].str();
      return false;
    }
    return true;
  }

  void DescribeTo(std::ostream * os) const override {*os << "matches " << pattern_;}

private:
  std::string pattern_;
  Check check_;
};

// Plans an easy path on a 200 ms ceiling while another thread holds the costmap lock for
// 1500 ms. Far past the ceiling, so this thread may lose up to 1300 ms between the helper
// taking the lock and the planner's clock start and the reported wait still reaches the
// ceiling. With a cancel check that returns at once the search is quick and finds a path, so
// the post-search fatal line fires. The search's own clock starts after the lock wait and it
// runs the cancel check before its first deadline check, so a cancel check that outlasts the
// ceiling makes the in-search fatal line fire instead, before any node is expanded.
void planWhileCostmapLockIsHeld(std::function<bool()> cancel_checker)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacFatalLineTest");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);

  node->declare_parameter("test.downsample_costmap", false);
  node->declare_parameter("test.angle_quantization_bins", 72);
  node->declare_parameter("test.minimum_turning_radius", 0.5);
  node->declare_parameter("test.lookup_table_size", 4.0);
  node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  node->declare_parameter("test.debug_visualizations", true);
  node->declare_parameter("test.max_planning_time", 0.2);

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.5;
  start.pose.position.y = 0.5;
  start.pose.orientation.w = 1.0;
  goal = start;
  goal.pose.position.x = 1.0;
  goal.pose.position.y = 1.0;

  std::promise<void> held;
  std::thread holder([&]() {
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(
        *(costmap_ros->getCostmap()->getMutex()));
      held.set_value();
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    });
  held.get_future().wait();
  try {
    planner->createPlan(start, goal, cancel_checker);   // aborts on the ceiling
  } catch (const std::exception & ex) {
    std::fprintf(stderr, "createPlan threw instead of aborting: %s\n", ex.what());
  }
  holder.join();
}

TEST(SmacTest, post_search_fatal_line_reports_lock_wait_and_where_the_time_went)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const std::string ms = "([0-9]+\\.[0-9]) ms";
  // Captures: 1 took, 2 lock wait, 3 pre-search setup, 4 search, 5 post-search, 6 total
  const std::string line =
    "SmacPlannerHybrid search exceeded hard planning ceiling of 200\\.0 ms \\(took " + ms +
    "\\)! Costmap lock wait: " + ms + ", Pre-search setup: " + ms + ", Search: " + ms +
    ", Post-search \\(path conversion and debug publishing\\): " + ms + ", Total: " + ms +
    ", Iterations: [0-9]+, Best heuristic dist: (n/a \\(no node scored\\)|[0-9]+\\.[0-9]{3})"
    ", Queue size: [0-9]+, Path found: yes \\([0-9]+ poses\\)\\. Hard terminating";
  ASSERT_DEATH(
    planWhileCostmapLockIsHeld([]() {return false;}),
    testing::MakeMatcher(
      new StderrMatches(
        line, [](const std::smatch & field) {
          // The one value this test can pin: the held lock shows up as the reported wait.
          const double lock_wait = std::stod(field[2].str());
          // The parts are consecutive intervals, so they add up to the total. A part that
          // counts another one again (the lock wait inside the setup) breaks the sum by the
          // lock wait, 200 ms or more. Five values printed to 0.1 ms: each is off by at most
          // 0.05 ms.
          const double parts = lock_wait + std::stod(field[3].str()) +
          std::stod(field[4].str()) + std::stod(field[5].str());
          const double total = std::stod(field[6].str());
          const double rounding = 5 * 0.05 + 1e-6;
          const bool parts_add_up = std::abs(parts - total) <= rounding;
          return lock_wait >= 200.0 && parts_add_up && field[1].str() == field[6].str();
        })));
}

TEST(SmacTest, in_search_fatal_line_reports_the_planners_lock_wait_and_setup)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const std::string ms = "([0-9]+\\.[0-9]) ms";
  // The line the search prints (a_star.cpp), reached through createPlan: the lock wait and
  // the setup are the planner's own measurements, "n/a" if it did not hand them to the search.
  // Captures: 1 took, 2 lock wait, 3 pre-search setup, 4 search, 5 total, 6 iterations
  const std::string line =
    "SmacPlannerHybrid exceeded hard planning time ceiling of 200\\.0 ms \\(took " + ms +
    "\\)! Costmap lock wait: " + ms + ", Pre-search setup: " + ms + ", Search: " + ms +
    ", Total: " + ms + ", Iterations: ([0-9]+), "
    "Best heuristic dist: (n/a \\(no node scored\\)|[0-9]+\\.[0-9]{3})"
    ", Queue size: [0-9]+, Path found: no \\(search still running\\)\\. Hard terminating";
  ASSERT_DEATH(
    planWhileCostmapLockIsHeld(
      []() {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        return false;
      }),
    testing::MakeMatcher(
      new StderrMatches(
        line, [](const std::smatch & field) {
          const double lock_wait = std::stod(field[2].str());
          const double search = std::stod(field[4].str());
          const double parts = lock_wait + std::stod(field[3].str()) + search;
          const double total = std::stod(field[5].str());
          // Four values printed to 0.1 ms: each is off by at most 0.05 ms
          const double rounding = 4 * 0.05 + 1e-6;
          // The held lock is the reported wait, the 250 ms cancel check is the search time
          // (no node expanded yet), and the three parts add up to the total.
          const bool parts_add_up = std::abs(parts - total) <= rounding;
          const bool search_is_the_cancel_check = search >= 250.0 && field[6].str() == "0";
          return lock_wait >= 200.0 && search_is_the_cancel_check && parts_add_up &&
                 field[1].str() == field[4].str();
        })));
}

// Plans on a 200 ms ceiling with a cancel check that outlasts it, so the search's own
// fail-stop line fires (a_star.cpp). With rebuild_search the planner is configured with a
// 5 s ceiling and a parameter change to 200 ms rebuilds its A* instance: the abort then
// shows the rebuilt search is the one that ran.
void hybridInSearchFailStop(bool rebuild_search)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacHybridFailStopLogger");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);

  node->declare_parameter("test.downsample_costmap", false);
  node->declare_parameter("test.angle_quantization_bins", 72);
  node->declare_parameter("test.minimum_turning_radius", 0.5);
  node->declare_parameter("test.lookup_table_size", 4.0);
  node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  node->declare_parameter("test.max_planning_time", rebuild_search ? 5.0 : 0.2);

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();
  if (rebuild_search) {
    node->set_parameter(rclcpp::Parameter("test.max_planning_time", 0.2));
  }

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.5;
  start.pose.position.y = 0.5;
  start.pose.orientation.w = 1.0;
  goal = start;
  goal.pose.position.x = 1.0;
  goal.pose.position.y = 1.0;

  fail_stop_logger::recordFatalLoggers();
  try {
    planner->createPlan(start, goal, fail_stop_logger::slowCancelCheck);   // aborts
  } catch (const std::exception & ex) {
    std::fprintf(stderr, "createPlan threw instead of aborting: %s\n", ex.what());
  }
}

// The in-search fail-stop line goes through the planner node's logger, which rcl publishes
// to /rosout, not through an unregistered rclcpp::get_logger("SmacPlannerHybrid"), which
// only reaches the console. Both A* instances the planner makes carry it.
TEST(SmacTest, in_search_fail_stop_line_goes_through_the_node_logger)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const std::string line = fail_stop_logger::inSearchLineUnder("SmacHybridFailStopLogger");
  ASSERT_DEATH(hybridInSearchFailStop(false), testing::ContainsRegex(line));
  ASSERT_DEATH(hybridInSearchFailStop(true), testing::ContainsRegex(line));
}

TEST(SmacTest, dynamic_gear_change_penalty_and_downsampling_rescaling)
{
  using json = nlohmann::json;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacGearDynTest");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("gear_dyn_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(200, 200, 0.05, -5.0, -5.0);

  node->declare_parameter("test.publish_analytic_expansion_trace", true);
  node->declare_parameter("test.downsample_costmap", false);
  node->declare_parameter("test.downsampling_factor", 2);
  node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
  node->declare_parameter("test.minimum_turning_radius", 0.5);
  node->declare_parameter("test.smooth_path", false);
  node->declare_parameter("test.analytic_expansion_max_length", 3.0);
  node->declare_parameter("test.analytic_expansion_ratio", 2.0);
  node->declare_parameter("test.lookup_table_size", 10.0);

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner->configure(node, "test", nullptr, costmap_ros);
  planner->activate();

  EXPECT_FLOAT_EQ(nav2_smac_planner::NodeHybrid::motion_table.gear_change_penalty, 0.0f);

  auto subscriber_node = std::make_shared<rclcpp::Node>("smac_gear_dyn_trace_sub");
  std::vector<std::string> batches;
  auto subscription = subscriber_node->create_subscription<std_msgs::msg::String>(
    "/analytic_expansion_trace", rclcpp::QoS(10),
    [&batches](std_msgs::msg::String::ConstSharedPtr message) {
      batches.push_back(message->data);
    });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(subscriber_node);
  for (int i = 0; i < 20; ++i) {
    executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  auto wait_for_batch = [&executor, &batches](size_t expected_count) {
      for (int i = 0; i < 100 && batches.size() < expected_count; ++i) {
        executor.spin_some();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      return batches.size() >= expected_count;
    };

  auto make_pose = [](double x, double y, double yaw) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header.frame_id = "map";
      pose.pose.position.x = x;
      pose.pose.position.y = y;
      pose.pose.orientation.z = std::sin(yaw / 2.0);
      pose.pose.orientation.w = std::cos(yaw / 2.0);
      return pose;
    };
  const auto start = make_pose(-1.188, 0.843, 252.0 * M_PI / 180.0);
  const auto goal = make_pose(-1.18, 0.90, 270.0 * M_PI / 180.0);
  auto no_cancel = []() {return false;};

  // 1. Default off-by-default (0.0, 0) -> gear_aware is false
  EXPECT_GE(planner->createPlan(start, goal, no_cancel).poses.size(), 4u);
  ASSERT_TRUE(wait_for_batch(1));
  const json batch0 = json::parse(batches[0]);
  bool saw_gear_aware_false = false;
  for (const auto & rec : batch0) {
    if (rec["event"] == "score") {
      EXPECT_FALSE(rec["gear_aware"].get<bool>());
      saw_gear_aware_false = true;
    }
  }
  EXPECT_TRUE(saw_gear_aware_false);

  // 2. Dynamically enable gear_change_penalty = 0.5 m (10.0 cells at 0.05 m/cell) and deferrals = 2
  const auto res_enable = node->set_parameters_atomically({
    rclcpp::Parameter("test.gear_change_penalty", 0.5),
    rclcpp::Parameter("test.analytic_gear_change_deferrals", 2)});
  ASSERT_TRUE(res_enable.successful);

  EXPECT_GE(planner->createPlan(start, goal, no_cancel).poses.size(), 4u);
  EXPECT_FLOAT_EQ(nav2_smac_planner::NodeHybrid::motion_table.gear_change_penalty, 10.0f);
  ASSERT_TRUE(wait_for_batch(2));
  const json batch1 = json::parse(batches[1]);
  bool saw_rs = false;
  bool saw_dubins_fwd = false;
  bool saw_dubins_rev = false;
  bool saw_gear_aware_true = false;
  for (const auto & rec : batch1) {
    if (rec["event"] == "candidate") {
      const std::string kind = rec["kind"].get<std::string>();
      if (kind == "reeds_shepp") {saw_rs = true;}
      if (kind == "single_gear_forward") {saw_dubins_fwd = true;}
      if (kind == "single_gear_reverse") {saw_dubins_rev = true;}
    } else if (rec["event"] == "score") {
      EXPECT_TRUE(rec["gear_aware"].get<bool>());
      saw_gear_aware_true = true;
    }
  }
  EXPECT_TRUE(saw_rs);
  EXPECT_TRUE(saw_dubins_fwd);
  EXPECT_TRUE(saw_dubins_rev);
  EXPECT_TRUE(saw_gear_aware_true);

  // 3. Dynamically enable downsample_costmap = true (downsampling_factor = 2 -> 0.10 m/cell)
  // gear_change_penalty in grid cells must rescale from 10.0f to 5.0f.
  const auto res_ds_on = node->set_parameters_atomically({
    rclcpp::Parameter("test.downsample_costmap", true),
    rclcpp::Parameter("test.downsampling_factor", 2)});
  ASSERT_TRUE(res_ds_on.successful);
  EXPECT_GE(planner->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_FLOAT_EQ(nav2_smac_planner::NodeHybrid::motion_table.gear_change_penalty, 5.0f);
  ASSERT_TRUE(wait_for_batch(3));

  // 4. Dynamically disable downsample_costmap = false -> must rescale back to 10.0f
  const auto res_ds_off = node->set_parameters_atomically({
    rclcpp::Parameter("test.downsample_costmap", false)});
  ASSERT_TRUE(res_ds_off.successful);
  EXPECT_GE(planner->createPlan(start, goal, no_cancel).poses.size(), 4u);
  EXPECT_FLOAT_EQ(nav2_smac_planner::NodeHybrid::motion_table.gear_change_penalty, 10.0f);
  ASSERT_TRUE(wait_for_batch(4));

  // 5. Verify analytic_expansion_max_length rescales with downsampling_factor on dynamic update:
  // Enable downsample_costmap = true (factor 2 -> 0.10 m/cell) and set
  // analytic_expansion_max_length = 1.2 m (12.0 downsampled cells; would be 24.0 cells if divided
  // only by base resolution 0.05 m). For a 1.8 m straight shot (18.0 downsampled cells),
  // 18.0 > 12.0 so the initial analytic shot from the start node MUST hit "distance_gate".
  const auto res_maxlen_ds = node->set_parameters_atomically({
    rclcpp::Parameter("test.downsample_costmap", true),
    rclcpp::Parameter("test.downsampling_factor", 2),
    rclcpp::Parameter("test.analytic_expansion_max_length", 1.2)});
  ASSERT_TRUE(res_maxlen_ds.successful);
  const auto far_start = make_pose(0.0, 0.0, 0.0);
  const auto far_goal = make_pose(1.8, 0.0, 0.0);
  EXPECT_GE(planner->createPlan(far_start, far_goal, no_cancel).poses.size(), 2u);
  ASSERT_TRUE(wait_for_batch(5));
  const json batch4 = json::parse(batches[4]);
  bool first_candidate_checked = false;
  for (const auto & rec : batch4) {
    if (rec["event"] == "candidate") {
      EXPECT_EQ(rec["outcome"].get<std::string>(), "distance_gate")
        << "1.8 m shot (18 downsampled cells) must exceed 1.2 m (12 downsampled cells) max_length";
      first_candidate_checked = true;
      break;
    }
  }
  EXPECT_TRUE(first_candidate_checked);

  planner->deactivate();
  planner->cleanup();
  planner.reset();
  executor.remove_node(subscriber_node->get_node_base_interface());
  subscription.reset();
  subscriber_node.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros.reset();
  node.reset();
}

TEST(SmacTest, multi_instance_downsampler_reconfig_preserves_and_revalidates_obstacle_heuristic)
{
  using Node = nav2_smac_planner::NodeHybrid;
  auto node_a = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacMultiA");
  auto node_b = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacMultiB");
  auto costmap_ros_a = std::make_shared<nav2_costmap_2d::Costmap2DROS>("costmap_multi_a");
  costmap_ros_a->on_configure(rclcpp_lifecycle::State());
  costmap_ros_a->getCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);

  node_a->declare_parameter("a.cache_obstacle_heuristic", true);
  node_a->declare_parameter("a.downsample_costmap", false);
  node_a->declare_parameter("a.downsampling_factor", 2);
  node_a->declare_parameter("a.minimum_turning_radius", 0.4);
  node_a->declare_parameter("a.lookup_table_size", 2.0);
  node_a->declare_parameter("a.smooth_path", false);

  node_b->declare_parameter("b.cache_obstacle_heuristic", true);
  node_b->declare_parameter("b.downsample_costmap", true);
  node_b->declare_parameter("b.downsampling_factor", 2);
  node_b->declare_parameter("b.minimum_turning_radius", 0.4);
  node_b->declare_parameter("b.lookup_table_size", 2.0);
  node_b->declare_parameter("b.smooth_path", false);

  // Share the same Costmap2DROS instance between Planner A (undownsampled) and
  // Planner B (downsampled) to exercise shared-_costmap ownership and cache revalidation.
  auto planner_a = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  auto planner_b = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_a->configure(node_a, "a", nullptr, costmap_ros_a);
  planner_a->activate();
  planner_b->configure(node_b, "b", nullptr, costmap_ros_a);
  planner_b->activate();

  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 0.5;
  start.pose.position.y = 0.5;
  start.pose.orientation.w = 1.0;
  goal.header.frame_id = "map";
  goal.pose.position.x = 3.5;
  goal.pose.position.y = 3.5;
  goal.pose.orientation.w = 1.0;
  auto no_cancel = []() {return false;};

  // 1. Planner A plans and caches its obstacle heuristic on costmap_ros_a->getCostmap().
  ASSERT_GT(planner_a->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_EQ(Node::obstacle_heuristic_costmap, costmap_ros_a->getCostmap());
  EXPECT_EQ(Node::motion_table.size_x, 100u);
  EXPECT_FLOAT_EQ(Node::motion_table.min_turning_radius, 8.0f);

  // Planner B (which has not downsampled yet and does not own obstacle_heuristic_costmap)
  // reconfigures its downsampler; it must NOT clear Planner A's active obstacle_heuristic_costmap,
  // and hot-path getObstacleHeuristic evaluation on an unexpanded cell must remain valid.
  ASSERT_TRUE(
    node_b->set_parameters_atomically({
    rclcpp::Parameter("b.downsample_costmap", false)}).successful);
  EXPECT_EQ(Node::obstacle_heuristic_costmap, costmap_ros_a->getCostmap())
    << "Unrelated planner downsampler teardown must not null another planner's heuristic costmap";
  EXPECT_GT(
    Node::getObstacleHeuristic(
      Node::Coordinates(20.0f, 20.0f, 0.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 2.0f),
    0.0f);

  // 2. Planner B re-enables downsampling, plans (taking ownership of the shared static pointer
  // with its 50x50 downsampled grid), and then disables downsampling (which nulls
  // NodeHybrid::obstacle_heuristic_costmap because Planner B owned it).
  // When Planner A plans again to the SAME goal, AStarAlgorithm::setGoal and setCollisionChecker
  // must rebuild the obstacle heuristic and restore motion_table for Planner A's 100x100 grid.
  ASSERT_TRUE(
    node_b->set_parameters_atomically({
    rclcpp::Parameter("b.downsample_costmap", true),
    rclcpp::Parameter("b.downsampling_factor", 2)}).successful);
  ASSERT_GT(planner_b->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_NE(Node::obstacle_heuristic_costmap, costmap_ros_a->getCostmap());
  EXPECT_EQ(Node::motion_table.size_x, 50u);
  EXPECT_FLOAT_EQ(Node::motion_table.min_turning_radius, 4.0f);

  ASSERT_TRUE(
    node_b->set_parameters_atomically({
    rclcpp::Parameter("b.downsample_costmap", false)}).successful);
  EXPECT_EQ(Node::obstacle_heuristic_costmap, nullptr);

  EXPECT_NO_THROW({
    EXPECT_GT(planner_a->createPlan(start, goal, no_cancel).poses.size(), 2u);
  });
  EXPECT_EQ(Node::obstacle_heuristic_costmap, costmap_ros_a->getCostmap());
  EXPECT_EQ(Node::motion_table.size_x, 100u);
  EXPECT_FLOAT_EQ(Node::motion_table.min_turning_radius, 8.0f);
  EXPECT_GT(
    Node::getObstacleHeuristic(
      Node::Coordinates(20.0f, 20.0f, 0.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 2.0f),
    0.0f);

  // 3. Reconfigure Planner B to use fewer angle bins (36 vs 72) and a higher cost_penalty
  // (10.0 vs 2.0) on the shared costmap with non-zero traversal cost. After Planner B plans,
  // Planner A (72 bins, cost_penalty 2.0) must restore its cached 72-bin distance heuristic
  // table in O(1) without recomputing OMPL distances and must rebuild the shared obstacle
  // heuristic table rather than reusing Planner B's cost_penalty expansion.
  const float * dist_table_ptr_a = Node::dist_heuristic_lookup_table.data();
  const int floored_a = static_cast<int>(std::floor(Node::size_lookup / 2.0f));
  const int ceiling_a = static_cast<int>(std::ceil(Node::size_lookup / 2.0f));
  const int probe_idx_a =
    ((-2 + floored_a) * ceiling_a * 72) + (2 * 72) + 1;
  ASSERT_LT(static_cast<size_t>(probe_idx_a), Node::dist_heuristic_lookup_table.size());
  Node::dist_heuristic_lookup_table[probe_idx_a] += 0.125f;
  const float expected_dist_h_a = Node::getDistanceHeuristic(
    Node::Coordinates(68.0f, 68.0f, 71.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 1.0f);
  EXPECT_GT(expected_dist_h_a, 0.0f);

  for (unsigned int cx = 0; cx < 100; ++cx) {
    for (unsigned int cy = 0; cy < 100; ++cy) {
      costmap_ros_a->getCostmap()->setCost(cx, cy, 128);
    }
  }
  ASSERT_TRUE(
    node_b->set_parameters_atomically({
    rclcpp::Parameter("b.angle_quantization_bins", 36),
    rclcpp::Parameter("b.cost_penalty", 10.0)}).successful);
  ASSERT_GT(planner_b->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_EQ(Node::motion_table.num_angle_quantization, 36u);
  const float * dist_table_ptr_b = Node::dist_heuristic_lookup_table.data();
  EXPECT_NE(dist_table_ptr_b, dist_table_ptr_a);
  const float h_b = Node::getObstacleHeuristic(
    Node::Coordinates(20.0f, 20.0f, 0.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 10.0f);

  ASSERT_GT(planner_a->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_EQ(Node::motion_table.num_angle_quantization, 72u);
  EXPECT_EQ(
    Node::dist_heuristic_lookup_table.size(),
    static_cast<size_t>(Node::size_lookup * std::ceil(Node::size_lookup / 2.0f) * 72u));
  EXPECT_EQ(Node::dist_heuristic_lookup_table.data(), dist_table_ptr_a)
    << "Alternating back to Planner A must reuse its cached distance heuristic buffer via swap";
  EXPECT_FLOAT_EQ(
    Node::getDistanceHeuristic(
      Node::Coordinates(68.0f, 68.0f, 71.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 1.0f),
    expected_dist_h_a)
    << "Alternating back to Planner A must preserve cached distance heuristic values";
  Node::dist_heuristic_lookup_table[probe_idx_a] -= 0.125f;
  const float h_a = Node::getObstacleHeuristic(
    Node::Coordinates(20.0f, 20.0f, 0.0f), Node::Coordinates(70.0f, 70.0f, 0.0f), 2.0f);
  EXPECT_LT(h_a, h_b);

  ASSERT_GT(planner_b->createPlan(start, goal, no_cancel).poses.size(), 2u);
  EXPECT_EQ(Node::motion_table.num_angle_quantization, 36u);
  EXPECT_EQ(Node::dist_heuristic_lookup_table.data(), dist_table_ptr_b)
    << "Alternating back to Planner B must reuse its cached distance heuristic buffer via swap";

  planner_b->deactivate();
  planner_b->cleanup();
  planner_b.reset();
  planner_a->deactivate();
  planner_a->cleanup();
  planner_a.reset();
  costmap_ros_a->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros_a.reset();
  node_b.reset();
  node_a.reset();
}

TEST(SmacTest, distance_heuristic_disk_cache_configure_reconfigure_and_plan_parity)
{
  using Node = nav2_smac_planner::NodeHybrid;
#ifndef _WIN32
  const int64_t pid = static_cast<int64_t>(::getpid());
#else
  const int64_t pid = 0;
#endif
  const auto base_dir = std::filesystem::temp_directory_path() /
    ("smac_hybrid_plugin_cache_" + std::to_string(pid) + "_" +
    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto cache_dir = base_dir / "dir1";
  const auto cache_dir_2 = base_dir / "dir2";
  struct DirCleanup
  {
    std::filesystem::path dir;
    ~DirCleanup()
    {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{base_dir};

  auto count_regular_files = [](const std::filesystem::path & dir) -> size_t {
      std::error_code ec;
      if (!std::filesystem::exists(dir, ec)) {
        return 0u;
      }
      size_t count = 0u;
      for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) {
          ++count;
        }
      }
      return count;
    };

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("cache_plugin_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(120, 120, 0.05, 0.0, 0.0);

  // Start (40, 40, yaw=0) to goal (40, 55, yaw=pi): 15 cells lateral offset.
  // With lookup_table_size=4.0 m (+/-40 cells), turning radius=0.6 m (12 cells), and
  // analytic_expansion_max_length=0.25 m (5 cells), A* must expand inside the lookup window
  // where nonholonomic distance exceeds the obstacle heuristic before analytic shots apply.
  geometry_msgs::msg::PoseStamped start, goal;
  start.header.frame_id = "map";
  start.pose.position.x = 2.0;
  start.pose.position.y = 2.0;
  start.pose.orientation.z = 0.0;
  start.pose.orientation.w = 1.0;
  goal.header.frame_id = "map";
  goal.pose.position.x = 2.0;
  goal.pose.position.y = 2.75;
  goal.pose.orientation.z = 1.0;
  goal.pose.orientation.w = 0.0;
  auto no_cancel = []() {return false;};

  auto make_node = [&](const std::string & node_name, const std::string & dir, bool declare_dir) {
      auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(node_name);
      node->declare_parameter("test.downsample_costmap", false);
      node->declare_parameter("test.angle_quantization_bins", 36);
      node->declare_parameter("test.minimum_turning_radius", 0.6);
      node->declare_parameter("test.lookup_table_size", 4.0);
      node->declare_parameter("test.analytic_expansion_max_length", 0.25);
      node->declare_parameter("test.motion_model_for_search", std::string("REEDS_SHEPP"));
      node->declare_parameter("test.smooth_path", false);
      if (declare_dir) {
        node->declare_parameter("test.distance_heuristic_cache_dir", dir);
      }
      return node;
    };

  // 1. Default-off safety + runtime parameter updates to cache_dir are rejected.
  Node::clearDistanceHeuristicMemoryCache();
  auto node_default = make_node("SmacDiskCacheDefault", "", false);
  auto planner_default = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_default->configure(node_default, "test", nullptr, costmap_ros);
  planner_default->activate();
  EXPECT_TRUE(node_default->get_parameter("test.distance_heuristic_cache_dir").as_string().empty());
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(count_regular_files(cache_dir), 0u);

  const auto reject_res = node_default->set_parameters_atomically({
    rclcpp::Parameter("test.distance_heuristic_cache_dir", cache_dir.string())});
  EXPECT_FALSE(reject_res.successful);
  EXPECT_EQ(count_regular_files(cache_dir), 0u);
  planner_default->deactivate();
  planner_default->cleanup();
  planner_default.reset();
  node_default.reset();

  // Configuring a planner with cache_dir after an uncached RAM table exists persists
  // the active RAM table without OMPL recomputation.
  auto node_cold = make_node("SmacDiskCacheCold", cache_dir.string(), true);
  auto planner_cold = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_cold->configure(node_cold, "test", nullptr, costmap_ros);
  planner_cold->activate();
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::MEMORY_ACTIVE);
  EXPECT_EQ(count_regular_files(cache_dir), 1u);

  const nav_msgs::msg::Path cold_plan = planner_cold->createPlan(start, goal, no_cancel);
  ASSERT_GT(cold_plan.poses.size(), 4u);
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::MEMORY_ACTIVE)
    << "Planning must hit the in-memory table with zero disk I/O";
  const Node::Coordinates start_cells(40.0f, 40.0f, 0.0f);
  const Node::Coordinates goal_cells(40.0f, 55.0f, 18.0f);
  const float obs_h = Node::getObstacleHeuristic(start_cells, goal_cells, 2.0f);
  const float dist_h = Node::getDistanceHeuristic(start_cells, goal_cells, obs_h);
  EXPECT_GT(dist_h, obs_h)
    << "Nonholonomic lookup heuristic must dominate obstacle heuristic inside the window";
  planner_cold->deactivate();
  planner_cold->cleanup();
  planner_cold.reset();
  node_cold.reset();

  // 2. Warm start (clearing RAM + state_space) hits disk cache with exact pose-by-pose parity.
  Node::clearDistanceHeuristicMemoryCache();
  Node::motion_table.state_space.reset();
  auto node_warm = make_node("SmacDiskCacheWarm", cache_dir.string(), true);
  auto planner_warm = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_warm->configure(node_warm, "test", nullptr, costmap_ros);
  planner_warm->activate();
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::DISK_CACHE);
  const nav_msgs::msg::Path warm_plan = planner_warm->createPlan(start, goal, no_cancel);
  ASSERT_EQ(warm_plan.poses.size(), cold_plan.poses.size());
  for (size_t i = 0u; i < cold_plan.poses.size(); ++i) {
    EXPECT_DOUBLE_EQ(warm_plan.poses[i].pose.position.x, cold_plan.poses[i].pose.position.x);
    EXPECT_DOUBLE_EQ(warm_plan.poses[i].pose.position.y, cold_plan.poses[i].pose.position.y);
    EXPECT_DOUBLE_EQ(
      warm_plan.poses[i].pose.orientation.z, cold_plan.poses[i].pose.orientation.z);
    EXPECT_DOUBLE_EQ(
      warm_plan.poses[i].pose.orientation.w, cold_plan.poses[i].pose.orientation.w);
  }

  // Even if the table is evicted from RAM before createPlan(), planning must stay RAM-only:
  // it must neither write a missing cache file nor read a biased cache file on disk.
  const nav2_smac_planner::DistanceHeuristicCacheKey key{
    81.0f, nav2_smac_planner::MotionModel::REEDS_SHEPP, 36u, 12.0f};
  const auto cache_file = nav2_smac_planner::distanceHeuristicCacheFilePath(
    cache_dir.string(), key);
  ASSERT_TRUE(std::filesystem::is_regular_file(cache_file));
  const auto backup_cache_file = base_dir / "clean_cache_backup.bin";
  std::filesystem::copy_file(cache_file, backup_cache_file);

  // (a) Delete the cache file, clear RAM, plan -> cache_dir stays empty (no disk write).
  std::filesystem::remove(cache_file);
  ASSERT_EQ(count_regular_files(cache_dir), 0u);
  Node::clearDistanceHeuristicMemoryCache();
  const nav_msgs::msg::Path evicted_write_plan = planner_warm->createPlan(start, goal, no_cancel);
  ASSERT_EQ(evicted_write_plan.poses.size(), cold_plan.poses.size());
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(count_regular_files(cache_dir), 0u)
    << "createPlan() must not write to the disk cache even on a RAM miss";

  // (b) Place a valid biased cache file on disk, clear RAM, plan -> createPlan() ignores it
  //     and reproduces cold_plan (proving zero disk reads during planning).
  std::filesystem::copy_file(backup_cache_file, cache_file);
  {
    std::ifstream in(cache_file, std::ios::binary);
    ASSERT_TRUE(in.is_open());
    nav2_smac_planner::DistanceHeuristicCacheHeader header{};
    in.read(reinterpret_cast<char *>(&header), sizeof(header));
    ASSERT_TRUE(static_cast<bool>(in));
    std::vector<float> payload(static_cast<size_t>(header.entry_count));
    in.read(
      reinterpret_cast<char *>(payload.data()),
      static_cast<std::streamsize>(payload.size() * sizeof(float)));
    ASSERT_TRUE(static_cast<bool>(in));
    in.close();

    // Penalize relative x < 0 strongly while setting relative x >= 0 to 0 to steer search.
    const size_t y_stride = 41u * 36u;
    for (size_t xi = 0u; xi < 81u; ++xi) {
      const float bias = (xi < 40u) ? 500.0f : 0.0f;
      for (size_t offset = 0u; offset < y_stride; ++offset) {
        payload[xi * y_stride + offset] = bias;
      }
    }
    nav2_smac_planner::computeDistanceHeuristicChecksums(
      payload.data(),
      payload.size() * sizeof(float),
      header.payload_crc32,
      header.payload_fnv1a);
    uint64_t ignored_fnv = 0u;
    nav2_smac_planner::computeDistanceHeuristicChecksums(
      &header,
      offsetof(nav2_smac_planner::DistanceHeuristicCacheHeader, header_crc32),
      header.header_crc32,
      ignored_fnv);
    std::ofstream out(cache_file, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    out.write(
      reinterpret_cast<const char *>(payload.data()),
      static_cast<std::streamsize>(payload.size() * sizeof(float)));
    out.flush();
    ASSERT_TRUE(static_cast<bool>(out));
  }

  Node::clearDistanceHeuristicMemoryCache();
  const nav_msgs::msg::Path evicted_read_plan = planner_warm->createPlan(start, goal, no_cancel);
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::COMPUTED);
  ASSERT_EQ(evicted_read_plan.poses.size(), cold_plan.poses.size());
  for (size_t i = 0u; i < cold_plan.poses.size(); ++i) {
    EXPECT_DOUBLE_EQ(
      evicted_read_plan.poses[i].pose.position.x, cold_plan.poses[i].pose.position.x);
    EXPECT_DOUBLE_EQ(
      evicted_read_plan.poses[i].pose.position.y, cold_plan.poses[i].pose.position.y);
  }

  planner_warm->deactivate();
  planner_warm->cleanup();
  planner_warm.reset();
  node_warm.reset();

  // 3. Reconfiguring with cache_dir_2 + dynamic turning-radius and downsampling changes.
  auto node_reconf = make_node("SmacDiskCacheReconf", cache_dir_2.string(), true);
  auto planner_reconf = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_reconf->configure(node_reconf, "test", nullptr, costmap_ros);
  planner_reconf->activate();
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::MEMORY_ACTIVE);
  EXPECT_EQ(count_regular_files(cache_dir_2), 1u);

  ASSERT_TRUE(
    node_reconf->set_parameters_atomically({
    rclcpp::Parameter("test.minimum_turning_radius", 0.8)}).successful);
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(count_regular_files(cache_dir_2), 2u);

  ASSERT_TRUE(
    node_reconf->set_parameters_atomically({
    rclcpp::Parameter("test.downsample_costmap", true),
    rclcpp::Parameter("test.downsampling_factor", 2)}).successful);
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::COMPUTED);
  EXPECT_EQ(count_regular_files(cache_dir_2), 3u);

  // Invalid dynamic lookup_table_size must be rejected without breaking the live A* instance.
  EXPECT_FALSE(
    node_reconf->set_parameters_atomically({
    rclcpp::Parameter("test.lookup_table_size", -0.125)}).successful);
  EXPECT_GT(planner_reconf->createPlan(start, goal, no_cancel).poses.size(), 2u);

  planner_reconf->deactivate();
  planner_reconf->cleanup();
  planner_reconf.reset();
  node_reconf.reset();

  // 4. End-to-end falsifiability: configuring a fresh planner with the exact same biased file
  //    on disk DOES load it (DISK_CACHE) and measurably alters createPlan().
  Node::clearDistanceHeuristicMemoryCache();
  auto node_biased = make_node("SmacDiskCacheBiased", cache_dir.string(), true);
  auto planner_biased = std::make_unique<nav2_smac_planner::SmacPlannerHybrid>();
  planner_biased->configure(node_biased, "test", nullptr, costmap_ros);
  planner_biased->activate();
  EXPECT_EQ(
    Node::getLastDistanceHeuristicLoadSource(),
    Node::DistanceHeuristicLoadSource::DISK_CACHE);
  const nav_msgs::msg::Path biased_plan = planner_biased->createPlan(start, goal, no_cancel);
  ASSERT_GT(biased_plan.poses.size(), 4u);
  bool plan_changed = biased_plan.poses.size() != cold_plan.poses.size();
  for (size_t i = 0u; !plan_changed && i < cold_plan.poses.size(); ++i) {
    const double dx =
      std::abs(biased_plan.poses[i].pose.position.x - cold_plan.poses[i].pose.position.x);
    const double dy =
      std::abs(biased_plan.poses[i].pose.position.y - cold_plan.poses[i].pose.position.y);
    if (dx > 1e-3 || dy > 1e-3) {
      plan_changed = true;
    }
  }
  EXPECT_TRUE(plan_changed)
    << "Mutating the persisted lookup table must measurably alter createPlan()";

  planner_biased->deactivate();
  planner_biased->cleanup();
  planner_biased.reset();
  node_biased.reset();
  costmap_ros->on_cleanup(rclcpp_lifecycle::State());
  costmap_ros.reset();
}
