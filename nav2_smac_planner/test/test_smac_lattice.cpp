// Copyright (c) 2021 Samsung Research America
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

#include <math.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_costmap_2d/costmap_subscriber.hpp"
#include "nav2_costmap_2d/inflation_layer.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/a_star.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/smac_planner_lattice.hpp"
#include "fail_stop_logger.hpp"

class RclCppFixture
{
public:
  RclCppFixture() {rclcpp::init(0, nullptr);}
  ~RclCppFixture() {rclcpp::shutdown();}
};
RclCppFixture g_rclcppfixture;

// Simple wrapper to be able to call a private member
class LatticeWrap : public nav2_smac_planner::SmacPlannerLattice
{
public:
  void callDynamicParams(std::vector<rclcpp::Parameter> parameters)
  {
    dynamicParametersCallback(parameters);
  }
};

// SMAC smoke tests for plugin-level issues rather than algorithms
// (covered by more extensively testing in other files)
// System tests in nav2_system_tests will actually plan with this work

TEST(SmacTest, test_smac_lattice)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeLattice =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacLatticeTest");
  nodeLattice->declare_parameter("test.debug_visualizations", rclcpp::ParameterValue(true));

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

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
  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerLattice>();
  try {
    // Expect to throw due to invalid prims file in param
    planner->configure(nodeLattice, "test", nullptr, costmap_ros);
  } catch (...) {
  }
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
  nodeLattice.reset();
}

class LatticeCheckerView : public nav2_smac_planner::SmacPlannerLattice
{
public:
  bool clearanceActive() const {return _collision_checker.footprintClearanceCostActive();}
};

// footprint_clearance_cost is Hybrid only: a Lattice planner whose node sets it plans exactly
// as one whose node does not, and its collision checker never applies the outline cost
TEST(SmacTest, lattice_ignores_footprint_clearance_cost)
{
  auto plan_with = [](bool option) {
      const std::string name = option ? "lattice_clearance_on" : "lattice_clearance_off";
      auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(name);
      auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
        name + "_costmap", "", name + "_costmap", true);
      costmap_ros->set_parameter(
        rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
      costmap_ros->declare_parameter(
        "inflation_layer.plugin", std::string("nav2_costmap_2d::InflationLayer"));
      costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.45);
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
      costmap_ros->getLayeredCostmap()->resizeMap(80, 60, 0.05, 0.0, 0.0);
      // A wall along y = 1.2 m and its inflation, centre to centre as the layer writes it
      auto * costmap = costmap_ros->getCostmap();
      const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros);
      for (unsigned int x = 0; x != 80; x++) {
        for (unsigned int y = 0; y != 60; y++) {
          const double cells = std::abs(static_cast<double>(y) - 24.0);
          costmap->setCost(
            x, y, cells * 0.05 <= inflation->getInflationRadius() ?
            inflation->computeCost(cells) : nav2_costmap_2d::FREE_SPACE);
        }
      }
      if (option) {
        node->declare_parameter("test.footprint_clearance_cost", true);
      }
      node->declare_parameter("test.smooth_path", false);
      auto planner = std::make_unique<LatticeCheckerView>();
      planner->configure(node, "test", nullptr, costmap_ros);
      planner->activate();
      geometry_msgs::msg::PoseStamped start, goal;
      start.header.frame_id = "map";
      start.pose.position.x = 0.5;
      start.pose.position.y = 0.8;
      start.pose.orientation.w = 1.0;
      goal = start;
      goal.pose.position.x = 3.0;
      const auto plan = planner->createPlan(start, goal, []() {return false;});
      EXPECT_FALSE(planner->clearanceActive());
      planner->deactivate();
      planner->cleanup();
      costmap_ros->on_cleanup(rclcpp_lifecycle::State());
      return plan;
    };

  const auto off = plan_with(false);
  const auto on = plan_with(true);
  ASSERT_GE(off.poses.size(), 2u);
  ASSERT_EQ(on.poses.size(), off.poses.size());
  for (size_t i = 0; i != off.poses.size(); i++) {
    EXPECT_EQ(on.poses[i].pose, off.poses[i].pose);
  }
}

TEST(SmacTest, test_smac_lattice_reconfigure)
{
  rclcpp_lifecycle::LifecycleNode::SharedPtr nodeLattice =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacLatticeTest");

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());

  auto planner = std::make_unique<LatticeWrap>();
  try {
    // Expect to throw due to invalid prims file in param
    planner->configure(nodeLattice, "test", nullptr, costmap_ros);
  } catch (...) {
  }
  planner->activate();

  auto rec_param = std::make_shared<rclcpp::AsyncParametersClient>(
    nodeLattice->get_node_base_interface(), nodeLattice->get_node_topics_interface(),
    nodeLattice->get_node_graph_interface(),
    nodeLattice->get_node_services_interface());

  auto results = rec_param->set_parameters_atomically(
    {rclcpp::Parameter("test.allow_unknown", false),
      rclcpp::Parameter("test.max_iterations", -1),
      rclcpp::Parameter("test.cache_obstacle_heuristic", true),
      rclcpp::Parameter("test.reverse_penalty", 5.0),
      rclcpp::Parameter("test.change_penalty", 1.0),
      rclcpp::Parameter("test.non_straight_penalty", 2.0),
      rclcpp::Parameter("test.cost_penalty", 2.0),
      rclcpp::Parameter("test.retrospective_penalty", 0.2),
      rclcpp::Parameter("test.analytic_expansion_ratio", 4.0),
      rclcpp::Parameter("test.max_planning_time", 10.0),
      rclcpp::Parameter("test.lookup_table_size", 30.0),
      rclcpp::Parameter("test.smooth_path", false),
      rclcpp::Parameter("test.analytic_expansion_max_length", 42.0),
      rclcpp::Parameter("test.tolerance", 42.0),
      rclcpp::Parameter("test.rotation_penalty", 42.0),
      rclcpp::Parameter("test.max_on_approach_iterations", 42),
      rclcpp::Parameter("test.terminal_checking_interval", 42),
      rclcpp::Parameter("test.allow_reverse_expansion", true)});

  try {
    // All of these params will re-init A* which will involve loading the control set file
    // which will cause an exception because the file does not exist. This will cause an
    // expected failure preventing parameter updates from being successfully processed
    rclcpp::spin_until_future_complete(
      nodeLattice->get_node_base_interface(),
      results);
  } catch (...) {
  }

  // So instead, lets call manually on a change
  std::vector<rclcpp::Parameter> parameters;
  parameters.push_back(rclcpp::Parameter("test.lattice_filepath", std::string("HI")));
  EXPECT_THROW(planner->callDynamicParams(parameters), std::runtime_error);
}

// Plans on a 200 ms ceiling with a cancel check that outlasts it, so the search's own
// fail-stop line fires (a_star.cpp). With rebuild_search the planner is configured with a
// 5 s ceiling and a parameter change to 200 ms rebuilds its A* instance: the abort then
// shows the rebuilt search is the one that ran.
void latticeInSearchFailStop(bool rebuild_search)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("SmacLatticeFailStopLogger");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
  costmap_ros->on_configure(rclcpp_lifecycle::State());
  costmap_ros->getCostmap()->resizeMap(100, 100, 0.05, 0.0, 0.0);
  node->declare_parameter("test.max_planning_time", rebuild_search ? 5.0 : 0.2);

  auto planner = std::make_unique<nav2_smac_planner::SmacPlannerLattice>();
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
// to /rosout. Both A* instances the planner makes carry it.
TEST(SmacTest, in_search_fail_stop_line_goes_through_the_node_logger)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const std::string line = fail_stop_logger::inSearchLineUnder("SmacLatticeFailStopLogger");
  ASSERT_DEATH(latticeInSearchFailStop(false), testing::ContainsRegex(line));
  ASSERT_DEATH(latticeInSearchFailStop(true), testing::ContainsRegex(line));
}
