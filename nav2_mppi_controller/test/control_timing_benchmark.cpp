// Copyright 2026 Jetacker contributors
// SPDX-License-Identifier: Apache-2.0
// Isolated stationary synthetic-state test: never publishes motor commands.
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <xtensor/xrandom.hpp>
#include "utils/costmap_fixture.hpp"
#include "utils/utils.hpp"
#include "nav2_util/control_timing.hpp"

TEST(ControlTimingBenchmark, AlternatingEnabledDisabledRealMPPI)
{
  rclcpp::init(0, nullptr);
  TestCostmapSettings settings{};
  auto costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "timing_map", "", "timing_map", true);
  costmap->set_parameter(rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap->declare_parameter("inflation_layer.plugin",
    std::string("nav2_costmap_2d::InflationLayer"));
  costmap->declare_parameter("inflation_layer.inflation_radius", 0.25);
  costmap->declare_parameter("inflation_layer.cost_scaling_factor", 6.0);
  costmap->set_parameter(rclcpp::Parameter("footprint", std::string(
      "[[0.170,0.151],[0.170,-0.151],[-0.156,-0.151],[-0.156,0.151]]")));
  costmap->set_parameter(rclcpp::Parameter("footprint_padding", 0.012));
  ASSERT_EQ(costmap->on_configure(rclcpp_lifecycle::State{}), nav2_util::CallbackReturn::SUCCESS);
  costmap->getLayeredCostmap()->resizeMap(
    settings.cells_x, settings.cells_y, settings.resolution, settings.origin_x, settings.origin_y);
  auto * grid = costmap->getCostmap();
  std::fill(grid->getCharMap(), grid->getCharMap() + settings.cells_x * settings.cells_y, 0);
  std::vector<double> measurements[2];
  std::vector<std::array<double, 2>> reference_commands;
  for (int block = 0; block < 4; ++block) {
    const bool enabled = (block == 1 || block == 2);  // ABBA order
    rclcpp::NodeOptions options;
    std::vector<rclcpp::Parameter> params;
    params.emplace_back("dummy.visualize", false);
    params.emplace_back("controller_frequency", 20.0);
    params.emplace_back("timing_enabled", enabled);
    params.emplace_back("dummy.batch_size", 1000);
    params.emplace_back("dummy.time_steps", 41);
    params.emplace_back("dummy.regenerate_noises", false);
    params.emplace_back("dummy.motion_model", "Ackermann");
    params.emplace_back("dummy.critics", std::vector<std::string>{
      "PathFollowCritic", "PathAlignCritic", "ObstaclesCritic"});
    params.emplace_back("dummy.ObstaclesCritic.consider_footprint", true);
    params.emplace_back("dummy.ObstaclesCritic.collision_check_footprint_only", true);
    options.parameter_overrides(params);
    auto node = getDummyNode(options);
    auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
    xt::random::seed(42);
    auto controller = getDummyController(node, tf, costmap);
    nav2_util::ControlTiming timing;
    timing.configure(node, "~/control_timing", .05);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node->get_node_base_interface());
    size_t published_windows = 0;
    auto sub = node->create_subscription<std_msgs::msg::String>(
      "~/control_timing", 4,
      [&](std_msgs::msg::String::ConstSharedPtr) {++published_windows;});
    auto pose = getDummyPointStamped(node, settings.getCenterPose());
    auto velocity = getDummyTwist();
    TestPathSettings path_settings{settings.getCenterPose(), 20, settings.resolution, 0};
    auto path = getIncrementalDummyPath(node, path_settings);
    path.header.frame_id = costmap->getGlobalFrameID();
    pose.header.frame_id = path.header.frame_id;
    controller->setPlan(path);
    for (int i = 0; i < 110; ++i) {
      const auto start = nav2_util::ControlTiming::Clock::now();
      {
        nav2_util::ControlTiming::Cycle cycle(timing);
        auto command = controller->computeVelocityCommands(pose, velocity, {});
        if (block == 0) {
          reference_commands.push_back({command.twist.linear.x, command.twist.angular.z});
        } else {
          EXPECT_DOUBLE_EQ(command.twist.linear.x, reference_commands[i][0]);
          EXPECT_DOUBLE_EQ(command.twist.angular.z, reference_commands[i][1]);
        }
        cycle.outcome(nav2_util::ControlTiming::Outcome::Completed);
      }
      // Include aggregation/serialization when timer fires, as real overhead.
      executor.spin_some();
      const double elapsed = nav2_util::ControlTiming::seconds(
        nav2_util::ControlTiming::Clock::now() - start);
      if (i >= 10) {measurements[enabled].push_back(elapsed);}
      std::this_thread::sleep_until(start + std::chrono::milliseconds(50));
    }
    if (enabled) {EXPECT_GE(published_windows, 3u);}
    timing.cleanup();
    controller->deactivate();
    controller->cleanup();
    executor.remove_node(node->get_node_base_interface());
  }
  for (int arm = 0; arm < 2; ++arm) {
    auto & v = measurements[arm];
    std::sort(v.begin(), v.end());
    ASSERT_EQ(v.size(), 200u);
    std::cout << "TIMING_BENCH enabled=" << arm << " samples=" << v.size()
              << " p50=" << v[99] << " p95=" << v[189]
              << " p99=" << v[197] << " max=" << v.back() << std::endl;
  }
  costmap->on_cleanup(rclcpp_lifecycle::State{});
  costmap.reset();
  rclcpp::shutdown();
}

// ObstaclesCritic.margin_from_true_clearance, off against on, on a recorded robot SE-corner
// costmap (the live batch: 500 x 41 x 3, live inflation 0.34 / 6.0, margin 0.01 in both arms).
// One cell far from the robot toggles every cycle, so the clearance field is rebuilt every cycle.
// ABBA blocks; prints p50/p95 of the whole computeVelocityCommands per arm and the added time.
TEST(ControlTimingBenchmark, TrueClearanceMarginRecordedSeCorner)
{
  rclcpp::init(0, nullptr);
  CostmapFixture fx;
  ASSERT_TRUE(loadCostmapFixture(
      std::string(MPPI_TEST_FIXTURE_DIR) + "/mppi_se_corner_costmap.txt", fx));
  auto costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "se_corner_map", "", "se_corner_map", true);
  costmap->set_parameter(rclcpp::Parameter("plugins", std::vector<std::string>{"inflation_layer"}));
  costmap->declare_parameter("inflation_layer.plugin",
    std::string("nav2_costmap_2d::InflationLayer"));
  costmap->declare_parameter("inflation_layer.inflation_radius", 0.34);
  costmap->declare_parameter("inflation_layer.cost_scaling_factor", 6.0);
  std::string fp = "[";
  for (size_t k = 0; k < fx.footprint.size(); ++k) {
    fp += (k ? ",[" : "[") + std::to_string(fx.footprint[k].x) + "," +
      std::to_string(fx.footprint[k].y) + "]";
  }
  fp += "]";
  costmap->set_parameter(rclcpp::Parameter("footprint", fp));  // Recorded footprint is padded.
  costmap->set_parameter(rclcpp::Parameter("footprint_padding", 0.0));
  ASSERT_EQ(costmap->on_configure(rclcpp_lifecycle::State{}), nav2_util::CallbackReturn::SUCCESS);
  costmap->getLayeredCostmap()->resizeMap(
    fx.size_x, fx.size_y, fx.resolution, fx.origin_x, fx.origin_y);
  auto * grid = costmap->getCostmap();
  std::copy(fx.costs.begin(), fx.costs.end(), grid->getCharMap());
  const unsigned char toggle_original = grid->getCharMap()[0];

  std::vector<double> measurements[2];
  std::vector<std::array<double, 2>> commands[2];
  size_t exceptions[2] = {0, 0};
  for (int block = 0; block < 4; ++block) {
    const bool on = (block == 1 || block == 2);  // ABBA order
    rclcpp::NodeOptions options;
    std::vector<rclcpp::Parameter> params;
    params.emplace_back("dummy.visualize", false);
    params.emplace_back("controller_frequency", 20.0);
    params.emplace_back("dummy.batch_size", 500);
    params.emplace_back("dummy.time_steps", 41);
    params.emplace_back("dummy.iteration_count", 3);
    params.emplace_back("dummy.model_dt", 0.05);
    params.emplace_back("dummy.temperature", 0.308);
    params.emplace_back("dummy.gamma", 0.012);
    params.emplace_back("dummy.regenerate_noises", false);
    params.emplace_back("dummy.motion_model", "Ackermann");
    params.emplace_back("dummy.AckermannConstraints.min_turning_r", 0.325);
    params.emplace_back("dummy.vx_max", 0.5);
    params.emplace_back("dummy.vx_min", -0.3);
    params.emplace_back("dummy.wz_max", 1.9);
    params.emplace_back("dummy.vx_std", 0.033);
    params.emplace_back("dummy.wz_std", 0.101);
    params.emplace_back("dummy.final_check_fallback_rollouts", 16);
    params.emplace_back("dummy.critics", std::vector<std::string>{
      "PathFollowCritic", "PathAlignCritic", "ObstaclesCritic"});
    params.emplace_back("dummy.ObstaclesCritic.consider_footprint", true);
    params.emplace_back("dummy.ObstaclesCritic.collision_check_footprint_only", true);
    params.emplace_back("dummy.ObstaclesCritic.repulsion_weight", 33.8);
    params.emplace_back("dummy.ObstaclesCritic.critical_weight", 100.0);
    params.emplace_back("dummy.ObstaclesCritic.collision_cost", 1000000.0);
    params.emplace_back("dummy.ObstaclesCritic.collision_margin_distance", 0.01);
    params.emplace_back("dummy.ObstaclesCritic.near_goal_distance", 0.187);
    params.emplace_back("dummy.ObstaclesCritic.margin_from_true_clearance", on);
    options.parameter_overrides(params);
    auto node = getDummyNode(options);
    auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
    xt::random::seed(42);
    auto controller = getDummyController(node, tf, costmap);
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = costmap->getGlobalFrameID();
    pose.header.stamp = node->get_clock()->now();
    pose.pose.position.x = fx.pose_x;
    pose.pose.position.y = fx.pose_y;
    pose.pose.orientation.z = std::sin(0.5 * fx.pose_yaw);
    pose.pose.orientation.w = std::cos(0.5 * fx.pose_yaw);
    nav_msgs::msg::Path path;
    path.header = pose.header;
    for (size_t k = 0; k < fx.plan_x.size(); ++k) {
      geometry_msgs::msg::PoseStamped p = pose;
      p.pose.position.x = fx.plan_x[k];
      p.pose.position.y = fx.plan_y[k];
      p.pose.orientation.z = std::sin(0.5 * fx.plan_yaw[k]);
      p.pose.orientation.w = std::cos(0.5 * fx.plan_yaw[k]);
      path.poses.push_back(p);
    }
    controller->setPlan(path);
    auto velocity = getDummyTwist();
    for (int i = 0; i < 110; ++i) {
      grid->getCharMap()[0] = (i % 2) ? nav2_costmap_2d::LETHAL_OBSTACLE : toggle_original;
      const auto start = std::chrono::steady_clock::now();
      std::array<double, 2> command{0.0, 0.0};
      try {
        auto cmd = controller->computeVelocityCommands(pose, velocity, {});
        command = {cmd.twist.linear.x, cmd.twist.angular.z};
      } catch (const std::exception &) {
        ++exceptions[on];
      }
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
      if (i >= 10) {
        measurements[on].push_back(ms);
        if (block < 2) {commands[on].push_back(command);}
      }
    }
    controller->deactivate();
    controller->cleanup();
  }
  grid->getCharMap()[0] = toggle_original;
  double p50[2], p95[2];
  for (int arm = 0; arm < 2; ++arm) {
    auto & v = measurements[arm];
    std::sort(v.begin(), v.end());
    ASSERT_EQ(v.size(), 200u);
    p50[arm] = v[99];
    p95[arm] = v[189];
    std::cout << "TRUE_CLEARANCE_BENCH option=" << arm << " samples=" << v.size()
              << " p50_ms=" << v[99] << " p95_ms=" << v[189] << " p99_ms=" << v[197]
              << " max_ms=" << v.back() << " exceptions=" << exceptions[arm] << std::endl;
  }
  size_t differing = 0;
  for (size_t i = 0; i < commands[0].size(); ++i) {
    differing += (commands[0][i] != commands[1][i]) ? 1u : 0u;
  }
  std::cout << "TRUE_CLEARANCE_BENCH added_p50_ms=" << (p50[1] - p50[0])
            << " added_p95_ms=" << (p95[1] - p95[0])
            << " commands_differing_first_blocks=" << differing << "/" << commands[0].size()
            << std::endl;
  costmap->on_cleanup(rclcpp_lifecycle::State{});
  costmap.reset();
  rclcpp::shutdown();
}
