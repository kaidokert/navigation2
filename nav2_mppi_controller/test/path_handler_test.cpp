// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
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
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "rcutils/logging.h"
#include "nav2_mppi_controller/tools/path_handler.hpp"
#include "nav2_mppi_controller/tools/utils.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_util/geometry_utils.hpp"
#include "tf2_ros/transform_broadcaster.h"

// Tests path handling

class RosLockGuard
{
public:
  RosLockGuard() {rclcpp::init(0, nullptr);}
  ~RosLockGuard() {rclcpp::shutdown();}
};
RosLockGuard g_rclcpp;

using namespace mppi;  // NOLINT

class PathHandlerWrapper : public PathHandler
{
public:
  PathHandlerWrapper()
  : PathHandler() {}

  void pruneGlobalPlanWrapper(nav_msgs::msg::Path & path, const PathIterator end)
  {
    return prunePlan(path, end);
  }

  double getMaxCostmapDistWrapper()
  {
    return getMaxCostmapDist();
  }

  std::pair<nav_msgs::msg::Path, PathIterator>
  getGlobalPlanConsideringBoundsInCostmapFrameWrapper(const geometry_msgs::msg::PoseStamped & pose)
  {
    return getGlobalPlanConsideringBoundsInCostmapFrame(pose);
  }

  bool transformPoseWrapper(
    const std::string & frame, const geometry_msgs::msg::PoseStamped & in_pose,
    geometry_msgs::msg::PoseStamped & out_pose) const
  {
    return transformPose(frame, in_pose, out_pose);
  }

  geometry_msgs::msg::PoseStamped transformToGlobalPlanFrameWrapper(
    const geometry_msgs::msg::PoseStamped & pose)
  {
    return transformToGlobalPlanFrame(pose);
  }

  void setGlobalPlanUpToInversion(const nav_msgs::msg::Path & path)
  {
    global_plan_up_to_inversion_ = path;
  }

  bool isWithinInversionTolerancesWrapper(const geometry_msgs::msg::PoseStamped & robot_pose)
  {
    return isWithinInversionTolerances(robot_pose);
  }

  nav_msgs::msg::Path & getInvertedPath()
  {
    return global_plan_up_to_inversion_;
  }

  unsigned int getInversionLocale() const
  {
    return inversion_locale_;
  }

  bool estimateGhostHeadingWrapper(
    const nav_msgs::msg::Path & transformed_plan,
    double & heading,
    double & heading_variance,
    double & seed_arc_length) const
  {
    return estimateGhostHeading(transformed_plan, heading, heading_variance, seed_arc_length);
  }

  void setGlobalPlan(const nav_msgs::msg::Path & path)
  {
    global_plan_ = path;
  }

  const nav_msgs::msg::Path & getGlobalPlan() const
  {
    return global_plan_;
  }

  void setInversionLocale(unsigned int locale)
  {
    inversion_locale_ = locale;
  }

  void setEnforcePathInversion(bool enforce)
  {
    enforce_path_inversion_ = enforce;
  }

  bool computeEscapeHeadingWrapper(double & heading) const
  {
    return computeEscapeHeading(heading);
  }

  void setHandoffEscapeAfterCycles(int cycles)
  {
    handoff_escape_after_cycles_ = cycles;
  }

  // Replace the node clock with a ROS-time clock whose time the test sets (fail-fast timer).
  void setTestTime(double seconds)
  {
    if (!test_clock_) {
      test_clock_ = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
      rcl_ret_t ret = rcl_enable_ros_time_override(test_clock_->get_clock_handle());
      ASSERT_EQ(ret, RCL_RET_OK);
      clock_ = test_clock_;
    }
    rcl_ret_t ret = rcl_set_ros_time_override(
      test_clock_->get_clock_handle(),
      static_cast<rcl_time_point_value_t>(std::llround(seconds * 1e9)));
    ASSERT_EQ(ret, RCL_RET_OK);
  }

  void checkHandoffFailFastWrapper(
    const geometry_msgs::msg::PoseStamped & pose, const HandoffCheck & check, bool consumed)
  {
    checkHandoffFailFast(pose, check, consumed);
  }

  bool isWithinInversionTolerancesCheck(
    const geometry_msgs::msg::PoseStamped & robot_pose, HandoffCheck & check)
  {
    return isWithinInversionTolerances(robot_pose, nullptr, nullptr, &check);
  }

  double sideUseXyToleranceWrapper(double v) const
  {
    return sideUseXyTolerance(v);
  }

  rclcpp::Clock::SharedPtr test_clock_;
};

// Helper: robot pose at (x, y) with the given yaw
geometry_msgs::msg::PoseStamped makePose(double x, double y, double yaw)
{
  geometry_msgs::msg::PoseStamped pose;
  pose.pose.position.x = x;
  pose.pose.position.y = y;
  pose.pose.orientation.z = sin(yaw / 2.0);
  pose.pose.orientation.w = cos(yaw / 2.0);
  return pose;
}

nav_msgs::msg::Path makeMicroCuspPath(const std::string & frame_id = "map")
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame_id;

  const std::vector<double> xs = {
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.34, 0.335, 0.33, 0.38, 0.45};
  for (const double x : xs) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = frame_id;
    pose.pose.position.x = x;
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }

  return path;
}

std::shared_ptr<nav2_costmap_2d::Costmap2DROS> makeConfiguredCostmapRos()
{
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  costmap_ros->set_parameters_atomically(
    {rclcpp::Parameter("global_frame", "odom"),
      rclcpp::Parameter("robot_base_frame", "base_link")});
  costmap_ros->on_configure(rclcpp_lifecycle::State{});
  return costmap_ros;
}

void publishIdentityTf(
  const std::shared_ptr<rclcpp_lifecycle::LifecycleNode> & node,
  const std::shared_ptr<tf2_ros::Buffer> & tf_buffer)
{
  auto tf_broadcaster = std::make_unique<tf2_ros::TransformBroadcaster>(node);
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map";
  t.child_frame_id = "base_link";
  t.transform.rotation.w = 1.0;
  tf_broadcaster->sendTransform(t);
  t.child_frame_id = "odom";
  tf_broadcaster->sendTransform(t);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < deadline) {
    if (tf_buffer->canTransform("map", "base_link", tf2::TimePointZero) &&
      tf_buffer->canTransform("map", "odom", tf2::TimePointZero))
    {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  FAIL() << "Timed out waiting for identity TFs";
}

TEST(PathHandlerTests, GetAndPrunePath)
{
  nav_msgs::msg::Path path;
  PathHandlerWrapper handler;

  path.header.frame_id = "fkframe";
  path.poses.resize(11);

  handler.setPath(path);
  auto & rtn_path = handler.getPath();
  EXPECT_EQ(path.header.frame_id, rtn_path.header.frame_id);
  EXPECT_EQ(path.poses.size(), rtn_path.poses.size());

  PathIterator it = rtn_path.poses.begin() + 5;
  handler.pruneGlobalPlanWrapper(rtn_path, it);
  auto rtn2_path = handler.getPath();
  EXPECT_EQ(rtn2_path.poses.size(), 6u);
}

TEST(PathHandlerTests, TestBounds)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  auto results = costmap_ros->set_parameters_atomically(
    {rclcpp::Parameter("global_frame", "odom"),
      rclcpp::Parameter("robot_base_frame", "base_link")});
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State state;
  costmap_ros->on_configure(state);

  // Test initialization and getting costmap basic metadata
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  EXPECT_EQ(handler.getMaxCostmapDistWrapper(), 2.5);

  // Set tf between map odom and base_link
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_ =
    std::make_unique<tf2_ros::TransformBroadcaster>(node);
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map";
  t.child_frame_id = "base_link";
  tf_broadcaster_->sendTransform(t);
  t.header.frame_id = "map";
  t.child_frame_id = "odom";
  tf_broadcaster_->sendTransform(t);

  // Test getting the global plans within a bounds window
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.resize(100);
  for (unsigned int i = 0; i != path.poses.size(); i++) {
    path.poses[i].pose.position.x = i;
    path.poses[i].header.frame_id = "map";
  }
  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 25.0;

  handler.setPath(path);
  auto [transformed_plan, closest] =
    handler.getGlobalPlanConsideringBoundsInCostmapFrameWrapper(robot_pose);
  auto & path_inverted = handler.getInvertedPath();
  EXPECT_EQ(closest - path_inverted.poses.begin(), 25);
  handler.pruneGlobalPlanWrapper(path_inverted, closest);
  auto & path_pruned = handler.getInvertedPath();
  EXPECT_EQ(path_pruned.poses.size(), 75u);
}

TEST(PathHandlerTests, TestTransforms)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State state;
  costmap_ros->on_configure(state);

  // Test basic transformations and path handling
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);

  // Set tf between map odom and base_link
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_ =
    std::make_unique<tf2_ros::TransformBroadcaster>(node);
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map";
  t.child_frame_id = "base_link";
  tf_broadcaster_->sendTransform(t);
  t.header.frame_id = "map";
  t.child_frame_id = "odom";
  tf_broadcaster_->sendTransform(t);

  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.resize(100);
  for (unsigned int i = 0; i != path.poses.size(); i++) {
    path.poses[i].pose.position.x = i;
    path.poses[i].header.frame_id = "map";
  }

  geometry_msgs::msg::PoseStamped robot_pose, output_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 2.5;

  EXPECT_TRUE(handler.transformPoseWrapper("map", robot_pose, output_pose));
  EXPECT_EQ(output_pose.pose.position.x, 2.5);

  EXPECT_THROW(handler.transformToGlobalPlanFrameWrapper(robot_pose), std::runtime_error);
  handler.setPath(path);
  EXPECT_NO_THROW(handler.transformToGlobalPlanFrameWrapper(robot_pose));

  auto [path_out, closest] =
    handler.getGlobalPlanConsideringBoundsInCostmapFrameWrapper(robot_pose);

  // Put it all together
  auto final_path = handler.transformPath(robot_pose);
  EXPECT_EQ(final_path.poses.size(), path_out.poses.size());
}

TEST(PathHandlerTests, TestInversionToleranceChecks)
{
  nav_msgs::msg::Path path;
  for (unsigned int i = 0; i != 10; i++) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = static_cast<double>(i);
    path.poses.push_back(pose);
  }
  path.poses.back().pose.orientation.w = 1;

  PathHandlerWrapper handler;
  handler.setGlobalPlanUpToInversion(path);

  // Not near (0,0)
  geometry_msgs::msg::PoseStamped robot_pose;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Exactly on top of it
  robot_pose.pose.position.x = 9;
  robot_pose.pose.orientation.w = 1.0;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Laterally of it
  robot_pose.pose.position.y = 9;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // On top but off angled
  robot_pose.pose.position.y = 0;
  robot_pose.pose.orientation.z = 0.8509035;
  robot_pose.pose.orientation.w = 0.525322;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // On top but off angled within tolerances
  robot_pose.pose.position.y = 0;
  robot_pose.pose.orientation.w = 0.9961947;
  robot_pose.pose.orientation.z = 0.0871558;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Offset spatially + off angled but both within tolerances
  robot_pose.pose.position.x = 9.10;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));
}

TEST(PathHandlerTests, GhostHeadingFiltersZigZagSeedNoise)
{
  PathHandlerWrapper handler;
  nav_msgs::msg::Path transformed_plan;
  transformed_plan.header.frame_id = "odom";

  const std::vector<std::pair<double, double>> pts = {
    {0.00, 0.00}, {0.05, 0.004}, {0.10, -0.004}, {0.15, 0.002}, {0.20, 0.000}};
  for (const auto & pt : pts) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = "odom";
    pose.pose.position.x = pt.first;
    pose.pose.position.y = pt.second;
    pose.pose.orientation.w = 1.0;
    transformed_plan.poses.push_back(pose);
  }

  double heading = 0.0;
  double heading_variance = 0.0;
  double seed_arc_length = 0.0;
  EXPECT_TRUE(
    handler.estimateGhostHeadingWrapper(
      transformed_plan, heading, heading_variance, seed_arc_length));
  EXPECT_NEAR(heading, 0.0f, 0.08f);
  EXPECT_GT(seed_arc_length, 0.15f);
  EXPECT_LT(heading_variance, 0.03);
}

TEST(PathHandlerTests, GhostPathContinuesCurrentSegmentInsteadOfBorrowingReversePoints)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("ghost_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.01));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));


  node->declare_parameter("dummy.ghost_min_seed_points", rclcpp::ParameterValue(2));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  const auto path = makeMicroCuspPath();
  handler.setPath(path);

  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 0.30;
  robot_pose.pose.orientation.w = 1.0;

  auto transformed = handler.transformPath(robot_pose);
  ASSERT_GT(transformed.poses.size(), 2u);

  const auto & last_pose = transformed.poses.back().pose.position;
  EXPECT_GT(last_pose.x, 0.34);
  EXPECT_NEAR(last_pose.y, 0.0, 1e-4);
}

TEST(PathHandlerTests, GhostPathDoesNotMutateGlobalPlanOrInversionLocale)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("ghost_state_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.01));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));


  node->declare_parameter("dummy.ghost_min_seed_points", rclcpp::ParameterValue(2));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  const auto path = makeMicroCuspPath();
  handler.setPath(path);
  const auto original_path = handler.getPath();
  const auto original_inversion_locale = handler.getInversionLocale();

  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 0.30;
  robot_pose.pose.orientation.w = 1.0;

  for (size_t i = 0; i < 20; ++i) {
    auto transformed = handler.transformPath(robot_pose);
    EXPECT_FALSE(transformed.poses.empty());
  }

  const auto & final_path = handler.getPath();
  ASSERT_EQ(final_path.poses.size(), original_path.poses.size());
  for (size_t i = 0; i < final_path.poses.size(); ++i) {
    EXPECT_DOUBLE_EQ(final_path.poses[i].pose.position.x, original_path.poses[i].pose.position.x);
    EXPECT_DOUBLE_EQ(final_path.poses[i].pose.position.y, original_path.poses[i].pose.position.y);
  }
  EXPECT_EQ(handler.getInversionLocale(), original_inversion_locale);
}

TEST(PathHandlerTests, GhostPathStopsBeforeLethalObstacle)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("ghost_obstacle_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.01));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));


  node->declare_parameter("dummy.ghost_min_seed_points", rclcpp::ParameterValue(2));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  unsigned int mx, my;
  ASSERT_TRUE(costmap_ros->getCostmap()->worldToMap(0.45, 0.0, mx, my));
  costmap_ros->getCostmap()->setCost(mx, my, nav2_costmap_2d::LETHAL_OBSTACLE);

  handler.setPath(makeMicroCuspPath());

  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 0.30;
  robot_pose.pose.orientation.w = 1.0;

  auto transformed = handler.transformPath(robot_pose);
  ASSERT_FALSE(transformed.poses.empty());
  EXPECT_LT(transformed.poses.back().pose.position.x, 0.45);
}

// Helper: create a pose with position and yaw (orientation around Z)
static geometry_msgs::msg::PoseStamped makeYawPose(
  double x, double y, double yaw_rad, const std::string & frame = "map")
{
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = frame;
  pose.pose.position.x = x;
  pose.pose.position.y = y;
  pose.pose.orientation = nav2_util::geometry_utils::orientationAroundZAxis(yaw_rad);
  return pose;
}

// Helper: create the M7 180° turn plan reverse segment (from real recording).
// This is a 3-segment Reeds-Shepp path: FWD arc, REV backup, FWD arc to goal.
// Only includes the end of segment 1 + full segment 2 + start of segment 3
// for a focused cusp-transition test.
[[maybe_unused]] static nav_msgs::msg::Path makeM7CuspPath(const std::string & frame = "map")
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame;

  // End of forward arc (segment 1, last 4 points)
  // pose_yaw matches travel direction (forward)
  path.poses.push_back(makeYawPose(0.766, -0.992, -1.762, frame));  // idx 26, -101°
  path.poses.push_back(makeYawPose(0.755, -1.046, -1.782, frame));  // idx 27, -102°
  path.poses.push_back(makeYawPose(0.744, -1.100, -1.885, frame));  // idx 28, -108°

  // Reverse segment (segment 2, 9 points) — real M7 recording data
  // pose_yaw points with robot nose (~-112° to -131°)
  // travel direction is OPPOSITE (~+71° to +55°, i.e. backing up)
  path.poses.push_back(makeYawPose(0.753, -1.073, -1.954, frame));  // idx 29, -112°, REV
  path.poses.push_back(makeYawPose(0.763, -1.046, -1.990, frame));  // idx 30, -114°
  path.poses.push_back(makeYawPose(0.774, -1.020, -2.025, frame));  // idx 31, -116°
  path.poses.push_back(makeYawPose(0.787, -0.994, -2.060, frame));  // idx 32, -118°
  path.poses.push_back(makeYawPose(0.800, -0.969, -2.094, frame));  // idx 33, -120°
  path.poses.push_back(makeYawPose(0.814, -0.944, -2.129, frame));  // idx 34, -122°
  path.poses.push_back(makeYawPose(0.829, -0.919, -2.164, frame));  // idx 35, -124°
  path.poses.push_back(makeYawPose(0.845, -0.895, -2.199, frame));  // idx 36, -126°
  path.poses.push_back(makeYawPose(0.856, -0.879, -2.291, frame));  // idx 37, -131°

  // Start of final forward arc (segment 3, first 4 points)
  // pose_yaw matches travel direction again (forward, completing turn)
  path.poses.push_back(makeYawPose(0.837, -0.901, -2.302, frame));  // idx 38, -132°, FWD
  path.poses.push_back(makeYawPose(0.818, -0.922, -2.321, frame));  // idx 39, -133°
  path.poses.push_back(makeYawPose(0.798, -0.943, -2.346, frame));  // idx 40, -134°
  path.poses.push_back(makeYawPose(0.778, -0.964, -2.375, frame));  // idx 41, -136°

  return path;
}

// Test that ghost heading estimation produces REVERSE travel direction
// for single-point post-handoff TGP from a reverse segment.
TEST(PathHandlerTests, GhostHeadingSinglePointReverseSegmentFlipsDirection)
{
  PathHandlerWrapper handler;

  // Set up global_plan_up_to_inversion_ as the reverse segment
  // (this is what PathHandler has after a FWD->REV handoff)
  nav_msgs::msg::Path reverse_segment;
  reverse_segment.header.frame_id = "map";
  // Reverse segment points (travel direction is ~+65° = backing up northeast)
  reverse_segment.poses.push_back(makeYawPose(0.753, -1.073, -1.954));  // -112°
  reverse_segment.poses.push_back(makeYawPose(0.763, -1.046, -1.990));  // -114°
  reverse_segment.poses.push_back(makeYawPose(0.774, -1.020, -2.025));  // -116°
  handler.setGlobalPlanUpToInversion(reverse_segment);

  // Simulate single-point TGP (only 1 point survived costmap clipping)
  nav_msgs::msg::Path single_point_tgp;
  single_point_tgp.header.frame_id = "odom";
  single_point_tgp.poses.push_back(makeYawPose(0.753, -1.073, -1.954, "odom"));  // pose_yaw = -112°

  double heading = 0.0, variance = 0.0, arc = 0.0;
  bool ok = handler.estimateGhostHeadingWrapper(single_point_tgp, heading, variance, arc);
  ASSERT_TRUE(ok);

  // The pose yaw is -112° (-1.954 rad), but the travel direction should be
  // flipped to ~+68° (+1.187 rad) because this is a reverse segment.
  // The displacement from pt[0] to pt[1] in global_plan_up_to_inversion_ is
  // (+0.010, +0.027), i.e. travel_dir = atan2(0.027, 0.010) ≈ +70°
  // So the ghost heading should be near +68° (≈ 1.19 rad), NOT -112°.
  const double expected_reverse_heading = std::atan2(
    reverse_segment.poses[1].pose.position.y - reverse_segment.poses[0].pose.position.y,
    reverse_segment.poses[1].pose.position.x - reverse_segment.poses[0].pose.position.x);

  EXPECT_NEAR(heading, expected_reverse_heading, 0.2)
    << "Ghost heading should point in travel (reverse) direction, not pose direction. "
    << "Got " << heading << " rad, expected ~" << expected_reverse_heading << " rad";
}

// Test that multi-point ghost heading naturally produces correct reverse direction
// (displacement-based heading already handles this)
TEST(PathHandlerTests, GhostHeadingMultiPointReverseSegmentUsesDisplacement)
{
  PathHandlerWrapper handler;

  // Multi-point reverse segment as TGP (2+ points)
  nav_msgs::msg::Path reverse_tgp;
  reverse_tgp.header.frame_id = "odom";
  // These are backing up: nose at -112° to -116° but moving northeast
  reverse_tgp.poses.push_back(makeYawPose(0.753, -1.073, -1.954, "odom"));
  reverse_tgp.poses.push_back(makeYawPose(0.763, -1.046, -1.990, "odom"));
  reverse_tgp.poses.push_back(makeYawPose(0.774, -1.020, -2.025, "odom"));
  reverse_tgp.poses.push_back(makeYawPose(0.787, -0.994, -2.060, "odom"));

  double heading = 0.0, variance = 0.0, arc = 0.0;
  bool ok = handler.estimateGhostHeadingWrapper(reverse_tgp, heading, variance, arc);
  ASSERT_TRUE(ok);

  // Displacement heading from consecutive points should be ~+65° (backing up)
  // NOT the pose heading of ~-115°
  EXPECT_GT(heading, 0.5) << "Multi-point heading should be positive (backing up northeast)";
  EXPECT_LT(heading, 1.5) << "Multi-point heading should be ~1.1 rad (~65°)";
  EXPECT_GT(arc, 0.05);
}

// ── Layer 1: time-adaptive handoff yaw gate ─────────────────────────────────
// Regression family for the M5 cusp-handoff deadlock (2026-09 Phase-1
// campaign): xy tolerance met, yaw error above tolerance, no escape existed.

TEST(PathHandlerTests, TestHandoffYawRelaxationUnlocks)
{
  nav_msgs::msg::Path path;
  for (unsigned int i = 0; i != 10; i++) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = static_cast<double>(i);
    path.poses.push_back(pose);
  }
  path.poses.back().pose.orientation.w = 1;  // cusp heading = 0

  PathHandlerWrapper handler;
  handler.setGlobalPlanUpToInversion(path);

  // On top of the cusp in xy, 0.6 rad off in yaw (tol 0.4, relax cap 0.8)
  auto robot_pose = makePose(9.0, 0.0, 0.6);

  // Blocked at the static tolerance
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Repeated blocked cycles must relax the gate until it unlocks
  bool unlocked = false;
  for (int cycle = 0; cycle != 300 && !unlocked; ++cycle) {
    unlocked = handler.isWithinInversionTolerancesWrapper(robot_pose);
  }
  EXPECT_TRUE(unlocked) <<
    "handoff gate never relaxed: the M5 deadlock (xy met, yaw blocked forever)";

  // Unlock must reset the blocked state: a fresh over-cap error blocks again
  auto worse_pose = makePose(9.0, 0.0, 1.2);
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(worse_pose));
}

TEST(PathHandlerTests, TestHandoffNoRelaxationWhenFarInXY)
{
  nav_msgs::msg::Path path;
  for (unsigned int i = 0; i != 10; i++) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = static_cast<double>(i);
    path.poses.push_back(pose);
  }
  path.poses.back().pose.orientation.w = 1;

  PathHandlerWrapper handler;
  handler.setGlobalPlanUpToInversion(path);

  // Far away in xy: many cycles must NOT accumulate relaxation
  auto far_pose = makePose(4.0, 3.0, 0.6);
  for (int cycle = 0; cycle != 200; ++cycle) {
    EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(far_pose));
  }

  // First arrival at the cusp with yaw over tolerance: still blocked (no
  // banked relaxation from the far cycles)
  auto near_pose = makePose(9.0, 0.0, 0.6);
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(near_pose));
}

// ── Layer 2: escape along the next segment after persistent blocking ────────
// The M5 deadlock geometry from the 2026-09 Phase-1 campaign: a ~0.28m first
// segment ending in a cusp, robot at the cusp with ~1.0 rad yaw error — above
// the relax cap, so Layer 1 alone must NOT unlock, and the escape policy must
// offer the post-cusp travel direction instead.
TEST(PathHandlerTests, TestHandoffEscapeHeadingAfterBlockedM5Regression)
{
  // Segment A: forward +x, 0.28 m; segment B: reversing back -x (inversion)
  nav_msgs::msg::Path full_plan;
  std::vector<std::pair<double, double>> pts = {
    {0.00, 0.0}, {0.04, 0.0}, {0.08, 0.0}, {0.12, 0.0}, {0.16, 0.0},
    {0.20, 0.0}, {0.24, 0.0}, {0.28, 0.0},           // cusp at index 7
    {0.23, 0.01}, {0.18, 0.02}, {0.13, 0.03}, {0.08, 0.04}};  // reverse leg
  for (const auto & [x, y] : pts) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = x;
    pose.pose.position.y = y;
    pose.pose.orientation.w = 1.0;
    full_plan.poses.push_back(pose);
  }
  nav_msgs::msg::Path segment_a = full_plan;
  segment_a.poses.resize(8);

  PathHandlerWrapper handler;
  handler.setEnforcePathInversion(true);
  handler.setGlobalPlan(full_plan);
  handler.setGlobalPlanUpToInversion(segment_a);
  handler.setInversionLocale(8u);  // first pose after the cusp

  // At the cusp in xy, 1.0 rad off in yaw: above the 0.8 relax cap
  auto robot_pose = makePose(0.28, 0.0, 1.0);

  double heading = 0.0;
  // Escape is DISABLED by default (handoff_escape_after_cycles <= 0): even a
  // long block must not engage it.
  for (int cycle = 0; cycle != 25; ++cycle) {
    EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));
    EXPECT_FALSE(handler.computeEscapeHeadingWrapper(heading)) <<
      "escape engaged while disabled, after " << cycle + 1 << " blocked cycles";
  }

  // Enable with a 20-cycle threshold: the accumulated block engages escape
  // with the post-cusp travel direction
  handler.setHandoffEscapeAfterCycles(20);
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));
  ASSERT_TRUE(handler.computeEscapeHeadingWrapper(heading)) <<
    "escape policy never engaged: the M5 deadlock would park here forever";
  // B leg travels -x (slightly +y): heading ~ pi
  EXPECT_NEAR(std::fabs(heading), M_PI, 0.30);

  // Leaving the xy tolerance resets the blocked state and disarms escape
  auto away_pose = makePose(1.5, 0.0, 1.0);
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(away_pose));
  EXPECT_FALSE(handler.computeEscapeHeadingWrapper(heading));
}

TEST(PathHandlerTests, TestHandoffRelaxationCapHolds)
{
  nav_msgs::msg::Path path;
  for (unsigned int i = 0; i != 10; i++) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = static_cast<double>(i);
    path.poses.push_back(pose);
  }
  path.poses.back().pose.orientation.w = 1;

  // Just under the 0.8 relax cap: unlocks once relaxation reaches it
  {
    PathHandlerWrapper handler;
    handler.setGlobalPlanUpToInversion(path);
    auto pose = makePose(9.0, 0.0, 0.79);
    bool unlocked = false;
    for (int cycle = 0; cycle != 400 && !unlocked; ++cycle) {
      unlocked = handler.isWithinInversionTolerancesWrapper(pose);
    }
    EXPECT_TRUE(unlocked);
  }

  // Above the cap: must NEVER unlock, no matter how long it blocks
  {
    PathHandlerWrapper handler;
    handler.setGlobalPlanUpToInversion(path);
    auto pose = makePose(9.0, 0.0, 0.85);
    for (int cycle = 0; cycle != 400; ++cycle) {
      EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(pose)) <<
        "relaxation exceeded its cap at cycle " << cycle;
    }
  }
}

TEST(PathHandlerTests, GhostPathPreservesReverseSegmentNoseOrientation)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("ghost_rev_orient_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.01));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_min_seed_points", rclcpp::ParameterValue(2));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // Reverse segment backing up along +Y while robot nose faces -90 deg (-M_PI_2),
  // followed by a long forward segment along -Y so it is not absorbed as a micro-stub.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.30, -M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.35, -M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.40, -M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.45, -M_PI_2));  // cusp
  path.poses.push_back(makeYawPose(0.50, 0.25, -M_PI_2));  // forward leg
  path.poses.push_back(makeYawPose(0.50, 0.05, -M_PI_2));
  handler.setPath(path);

  auto robot_pose = makeYawPose(0.50, 0.35, -M_PI_2, "odom");
  auto transformed = handler.transformPath(robot_pose);
  ASSERT_GT(transformed.poses.size(), 3u);

  // Appended ghost poses must continue along +Y (y > 0.45) while keeping the
  // robot nose orientation (-M_PI_2), NOT flipping 180 deg to +M_PI_2.
  EXPECT_GT(transformed.poses.back().pose.position.y, 0.45);
  const double ghost_yaw = tf2::getYaw(transformed.poses.back().pose.orientation);
  EXPECT_NEAR(ghost_yaw, -M_PI_2, 0.05);
}

TEST(PathHandlerTests, TerminalGoalSnapMicroStubIsAbsorbedOnReverse90)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("rev90_stub_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.35));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(2.5));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // Reproduce office #16 reverse-right-90 terminal cusp + 4.2cm forward goal-snap stub.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.703, 0.340, -1.969));
  path.poses.push_back(makeYawPose(0.758, 0.436, -1.805));
  path.poses.push_back(makeYawPose(0.777, 0.533, -1.724));
  path.poses.push_back(makeYawPose(0.782, 0.582, -1.646));  // cusp (-94.3 deg)
  path.poses.push_back(makeYawPose(0.780, 0.540, -M_PI_2));  // 4.2cm forward stub (-90.0 deg)

  handler.setPath(path);
  EXPECT_EQ(handler.getInversionLocale(), 4u);
  ASSERT_EQ(handler.getInvertedPath().poses.size(), 4u);
  EXPECT_NEAR(tf2::getYaw(handler.getInvertedPath().poses.back().pose.orientation), -M_PI_2, 1e-4);

  // Even when the robot reaches the cusp within inversion tolerances, or is
  // laterally offset by 0.22m on a 1-pose exhausted segment, the aligned
  // terminal micro-stub must NOT trigger a forward gear handoff.
  auto robot_at_cusp = makeYawPose(0.782, 0.582, -M_PI_2, "odom");
  auto transformed = handler.transformPath(robot_at_cusp);
  EXPECT_EQ(handler.getInversionLocale(), 4u);
  EXPECT_GE(transformed.poses.size(), 2u);
  auto robot_exhausted_lateral = makeYawPose(0.562, 0.582, -M_PI_2, "odom");
  auto transformed_exhausted = handler.transformPath(robot_exhausted_lateral);
  EXPECT_EQ(handler.getInversionLocale(), 4u)
    << "terminal_stub_aligned_ must never hand off even when pre-cusp segment is exhausted";

  // Forward approach + 4cm reverse micro-stub (yaw_diff = 0.12 rad <= 0.175 rad)
  // must also preserve aligned goal yaw on appended ghost poses rather than
  // overwriting with forward travel heading (0 rad).
  nav_msgs::msg::Path fwd_path;
  fwd_path.header.frame_id = "map";
  fwd_path.poses.push_back(makeYawPose(0.20, 0.50, 0.0));
  fwd_path.poses.push_back(makeYawPose(0.30, 0.50, 0.0));
  fwd_path.poses.push_back(makeYawPose(0.40, 0.50, 0.0));
  fwd_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));   // cusp
  fwd_path.poses.push_back(makeYawPose(0.46, 0.50, 0.12));  // 4cm reverse stub (yaw=0.12 rad)
  handler.setPath(fwd_path);
  auto fwd_transformed = handler.transformPath(makeYawPose(0.42, 0.50, 0.0, "odom"));
  ASSERT_GT(fwd_transformed.poses.size(), 2u);
  EXPECT_NEAR(tf2::getYaw(fwd_transformed.poses.back().pose.orientation), 0.12, 1e-4);

  // Negative regression 1: a genuine 12.3cm closing forward leg (> 8cm terminal_stub_max_length)
  // or a 20 deg yaw jump (> 10 deg terminal_stub_max_yaw_diff) must NOT be absorbed, even when
  // micro_cusp_length_threshold (0.30m) and inversion_xy_tolerance (0.15m) are wider.
  nav_msgs::msg::Path closing_leg_path;
  closing_leg_path.header.frame_id = "map";
  closing_leg_path.poses.push_back(makeYawPose(0.50, 0.20, -M_PI_2));
  closing_leg_path.poses.push_back(makeYawPose(0.50, 0.35, -M_PI_2));
  closing_leg_path.poses.push_back(makeYawPose(0.50, 0.50, -1.65));    // cusp
  closing_leg_path.poses.push_back(makeYawPose(0.50, 0.377, -M_PI_2));  // 12.3cm closing leg
  handler.setPath(closing_leg_path);
  EXPECT_NEAR(tf2::getYaw(handler.getInvertedPath().poses.back().pose.orientation), -1.65, 1e-4);
  auto after_closing_handoff = handler.transformPath(makeYawPose(0.50, 0.50, -1.65, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 0u);
  EXPECT_GE(after_closing_handoff.poses.size(), 2u);

  // Negative regression 2: when the active goal checker passed to computeVelocityCommands()
  // has a tighter XY tolerance (0.05m) than an 8cm forward terminal stub (x=0.50 -> x=0.58),
  // the stub lies outside the actual goal checker region and must NOT remain absorbed;
  // reaching x=0.50 must hand off to the stub even when setPath() ran before setGoalChecker().
  class TightTestGoalChecker : public nav2_core::GoalChecker
  {
public:
    explicit TightTestGoalChecker(double xy_tol)
    : xy_tol_(xy_tol) {}
    void initialize(
      const rclcpp_lifecycle::LifecycleNode::WeakPtr &,
      const std::string &,
      const std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) override {}
    void reset() override {}
    bool isGoalReached(
      const geometry_msgs::msg::Pose &,
      const geometry_msgs::msg::Pose &,
      const geometry_msgs::msg::Twist &) override {return false;}
    bool getTolerances(
      geometry_msgs::msg::Pose & pose_tolerance,
      geometry_msgs::msg::Twist &) override
    {
      pose_tolerance.position.x = xy_tol_;
      pose_tolerance.position.y = xy_tol_;
      return true;
    }

private:
    double xy_tol_;
  };

  PathHandlerWrapper tight_goal_handler;
  auto tight_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("rev_tight_goal_node");
  tight_node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(9999.9));
  tight_node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  tight_node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  tight_node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.35));
  tight_node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  ParametersHandler tight_param_handler(tight_node);
  tight_goal_handler.initialize(
    tight_node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &tight_param_handler);

  nav_msgs::msg::Path outside_goal_tol_path;
  outside_goal_tol_path.header.frame_id = "map";
  outside_goal_tol_path.poses.push_back(makeYawPose(0.70, 0.50, 0.0));
  outside_goal_tol_path.poses.push_back(makeYawPose(0.60, 0.50, 0.0));
  outside_goal_tol_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));   // reverse cusp
  outside_goal_tol_path.poses.push_back(makeYawPose(0.58, 0.50, 0.05));  // +8cm forward stub (>5cm)
  tight_goal_handler.setPath(outside_goal_tol_path);
  TightTestGoalChecker tight_checker(0.05);
  tight_goal_handler.setGoalChecker(&tight_checker);
  // Original cusp orientation is restored because 0.08m > 0.05m active goal checker tolerance.
  EXPECT_NEAR(
    tf2::getYaw(tight_goal_handler.getInvertedPath().poses.back().pose.orientation), 0.0, 1e-4);
  // Reaching the cusp hands off to the required forward closing segment.
  auto handed_off = tight_goal_handler.transformPath(makeYawPose(0.50, 0.50, 0.0, "odom"));
  EXPECT_EQ(tight_goal_handler.getInversionLocale(), 0u);
  ASSERT_GE(handed_off.poses.size(), 2u);
  EXPECT_NEAR(handed_off.poses.front().pose.position.x, 0.50, 1e-4);
  EXPECT_NEAR(handed_off.poses.back().pose.position.x, 0.58, 1e-4);
}

TEST(PathHandlerTests, SinglePosePostCuspSegmentRetainsTwoPosesAfterHandoff)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("single_pose_handoff_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.05));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.40));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.01));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.30, -M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.40, -M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.50, -M_PI_2));  // cusp
  path.poses.push_back(makeYawPose(0.50, 0.42, -M_PI_2));  // 1 post-cusp pose (8cm > 5cm tol)
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);

  auto robot_at_cusp = makeYawPose(0.50, 0.50, -M_PI_2, "odom");
  auto transformed = handler.transformPath(robot_at_cusp);
  EXPECT_EQ(handler.getInversionLocale(), 0u);
  EXPECT_GE(transformed.poses.size(), 2u);

  // Even when the robot moves closer to the final post-cusp pose than the cusp,
  // the 2-pose post-cusp segment retains both poses so critics still see 1 segment.
  auto near_post_cusp_end = makeYawPose(0.50, 0.43, -M_PI_2, "odom");
  auto transformed_near_end = handler.transformPath(near_post_cusp_end);
  EXPECT_EQ(transformed_near_end.poses.size(), 2u);

  // When the preceding pose lies outside the local costmap bounds, 1 pose is
  // acceptable as a fallback so getGlobalPlanConsideringBoundsInCostmapFrame()
  // does not return an empty plan and cause transformPath() to throw InvalidPath.
  nav_msgs::msg::Path sparse_path;
  sparse_path.header.frame_id = "map";
  sparse_path.poses.push_back(makeYawPose(-50.0, -50.0, 0.0));  // out of costmap bounds
  sparse_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));    // inside costmap bounds
  handler.setPath(sparse_path);
  auto sparse_transformed = handler.transformPath(makeYawPose(0.50, 0.50, 0.0, "odom"));
  EXPECT_EQ(sparse_transformed.poses.size(), 1u);
}

TEST(PathHandlerTests, SinglePointReverseGhostHeadingAfterTransformPathPrune)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("single_pt_rev_prune_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.exhausted_cusp_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_min_seed_points", rclcpp::ParameterValue(2));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // Pre-cusp reverse segment: robot backs along -Y (0.50, 0.45 -> 0.50, 0.25)
  // while nose points +Y (+M_PI_2), followed by a forward leg along +Y.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.45, M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.35, M_PI_2));
  path.poses.push_back(makeYawPose(0.50, 0.25, M_PI_2));  // reverse cusp at y=0.25
  path.poses.push_back(makeYawPose(0.50, 0.35, M_PI_2));  // forward leg along +Y
  path.poses.push_back(makeYawPose(0.50, 0.55, M_PI_2));
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);

  // Place robot laterally offset at (0.68, 0.24) so closest_point is the final
  // pre-cusp pose (0.50, 0.25) -> prunePlan reduces global_plan_up_to_inversion_
  // to 1 pose, while cusp_dist = 0.18m > 0.15m prevents handoff.
  auto robot_pose = makeYawPose(0.68, 0.24, M_PI_2, "odom");
  auto transformed = handler.transformPath(robot_pose);
  ASSERT_EQ(handler.getInvertedPath().poses.size(), 1u);
  ASSERT_GT(transformed.poses.size(), 1u);

  // Ghost points must extend in the REVERSE travel direction (-Y, y < 0.25),
  // NOT along the nose direction (+Y, y > 0.25).
  EXPECT_LT(transformed.poses.back().pose.position.y, 0.25)
    << "Single-point reverse segment after prunePlan must extend ghost along -Y (reverse travel)";
  EXPECT_NEAR(tf2::getYaw(transformed.poses.back().pose.orientation), M_PI_2, 1e-4);
}

TEST(PathHandlerTests, ExhaustedSegmentLateralCuspMissHandsOffAndGuardsEarlyAlongTrack)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("exhausted_handoff_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.27));
  node->declare_parameter("dummy.exhausted_cusp_xy_tolerance", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.exhausted_cusp_yaw_tolerance", rclcpp::ParameterValue(0.65));
  node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.30));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // Forward segment along +X (x=0.20 -> x=0.50, y=0.20, yaw=0.0), then reverse leg along -X.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.20, 0.20, 0.0));
  path.poses.push_back(makeYawPose(0.30, 0.20, 0.0));
  path.poses.push_back(makeYawPose(0.40, 0.20, 0.0));
  path.poses.push_back(makeYawPose(0.50, 0.20, 0.0));  // cusp at (0.50, 0.20)
  path.poses.push_back(makeYawPose(0.40, 0.25, 0.1));  // reverse leg
  path.poses.push_back(makeYawPose(0.30, 0.35, 0.3));
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 4u);

  // 1. Unexhausted straight approach 14cm before cusp (x=0.36, y=0.20, yaw=0.0):
  // Euclidean dist = 0.14m <= 0.15m and yaw_err = 0.0, but poses.size() >= 2 and
  // along_track_remaining = 0.14m > 0.015m -> must NOT hand off early.
  auto early_pose = makeYawPose(0.36, 0.20, 0.0, "odom");
  auto early_transformed = handler.transformPath(early_pose);
  EXPECT_EQ(handler.getInversionLocale(), 4u)
    << "Straight approach 14cm before cusp must not hand off early";

  // 2. Exhausted segment abeam of cusp at 22cm lateral offset (x=0.51, y=0.42, yaw=0.45):
  // closest_point is the cusp pose (0.50, 0.20), so prunePlan reduces the pre-cusp
  // segment to 1 pose (exhausted). Euclidean dist = 0.2202m <= 0.30m and yaw = 0.45 <= 0.65
  // -> must hand off immediately to the reverse segment!
  auto abeam_pose = makeYawPose(0.51, 0.42, 0.45, "odom");
  auto handed_off = handler.transformPath(abeam_pose);
  EXPECT_EQ(handler.getInversionLocale(), 0u)
    << "Exhausted segment at 22cm lateral offset must hand off to post-cusp segment";
  EXPECT_GE(handed_off.poses.size(), 2u);

  // 3. Stationary laterally-offset pose with along_track_remaining > 0.03m:
  // Reset path and place robot at (0.46, 0.40, yaw=0.45) where closest_point is (0.50, 0.20)
  // (1 pose exhausted) and along_track_remaining = 0.04m > 0.03m. Calling transformPath()
  // repeatedly at the exact same stationary pose must NOT expire the hold (counts movement,
  // not stationary calls).
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 4u);
  auto exhausted_early_pose = makeYawPose(0.46, 0.40, 0.45, "odom");
  for (int i = 0; i < 25; ++i) {
    handler.transformPath(exhausted_early_pose);
    EXPECT_EQ(handler.getInversionLocale(), 4u)
      << "Stationary calls must never expire exhausted along-track hold (call " << i << ")";
  }

  // When the robot actually moves (15 distinct 1.5 mm lateral/oscillation steps in the
  // lateral-dominated cusp zone, including across an equivalent replan to the same cusp),
  // the movement counter accumulates and unlocks on step 16.
  for (int i = 1; i <= 14; ++i) {
    if (i == 8) {
      // Equivalent replan to the same cusp at (0.50, 0.20, 0.0) must preserve progress.
      handler.setPath(path);
    }
    auto moving_pose = makeYawPose(0.46, 0.40 + 0.0015 * i, 0.45, "odom");
    handler.transformPath(moving_pose);
    EXPECT_EQ(handler.getInversionLocale(), 4u) << "Held at moving step " << i;
  }
  handler.transformPath(makeYawPose(0.46, 0.40 + 0.0015 * 15, 0.45, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 0u)
    << "Exhausted lateral cusp hold unlocks after 15 real motion steps";

  // 4. Sparse-path negative test: a sparse pre-cusp segment [(0.00, 0.20), (0.50, 0.20)]
  // where min_by picks the cusp (0.50, 0.20) while the robot is at x=0.31, y=0.20
  // (19cm short along-track, 0cm lateral offset). Pruning leaves only 1 pose, but this is
  // longitudinal shortfall, NOT lateral exhaustion — neither stationary calls nor small
  // steps at 16-19cm short may hand off early.
  nav_msgs::msg::Path sparse_cusp_path;
  sparse_cusp_path.header.frame_id = "map";
  sparse_cusp_path.poses.push_back(makeYawPose(0.00, 0.20, 0.0));
  sparse_cusp_path.poses.push_back(makeYawPose(0.50, 0.20, 0.0));  // cusp at (0.50, 0.20)
  sparse_cusp_path.poses.push_back(makeYawPose(0.40, 0.25, 0.1));  // reverse leg
  sparse_cusp_path.poses.push_back(makeYawPose(0.30, 0.35, 0.3));
  handler.setPath(sparse_cusp_path);
  ASSERT_EQ(handler.getInversionLocale(), 2u);
  for (int i = 0; i < 25; ++i) {
    auto sparse_short_pose = makeYawPose(0.31 + 0.0015 * i, 0.20, 0.0, "odom");
    handler.transformPath(sparse_short_pose);
    ASSERT_EQ(handler.getInvertedPath().poses.size(), 1u);
    EXPECT_EQ(handler.getInversionLocale(), 2u)
      << "Sparse path 15-19cm short along-track must not hand off early (step " << i << ")";
  }
}

TEST(PathHandlerTests, ShortSetupMustBeTraversedBeforeCuspHandoff)
{
  // #112: a fresh 11.5 cm setup fits entirely inside the 15 cm arrival
  // radius. That does not mean the positioning stroke has been executed.
  for (const double direction : {-1.0, 1.0}) {
    PathHandlerWrapper handler;
    auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(
      direction < 0.0 ? "short_reverse_setup" : "short_forward_setup");
    node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
    node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
    node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
    node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
    node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
    node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
    auto costmap_ros = makeConfiguredCostmapRos();
    ParametersHandler parameters(node);
    handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
    publishIdentityTf(node, costmap_ros->getTfBuffer());

    nav_msgs::msg::Path path;
    path.header.frame_id = "map";
    path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
    path.poses.push_back(makeYawPose(0.50 + direction * 0.0575, 0.50, 0.0));
    path.poses.push_back(makeYawPose(0.50 + direction * 0.115, 0.50, 0.0));
    path.poses.push_back(makeYawPose(0.50 + direction * 0.0575, 0.50, 0.0));
    path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
    handler.setPath(path);
    ASSERT_EQ(handler.getInversionLocale(), 3u);

    for (int call = 0; call < 25; ++call) {
      handler.transformPath(makeYawPose(0.50, 0.50, 0.0, "odom"));
      ASSERT_EQ(handler.getInversionLocale(), 3u)
        << "An unconsumed short setup cannot expire while stationary";
    }

    // Nearest-point pruning can leave just the cusp before actual arrival.
    path.poses.erase(path.poses.begin() + 1);
    handler.setPath(path);
    ASSERT_EQ(handler.getInversionLocale(), 2u);
    handler.transformPath(makeYawPose(0.50 + direction * 0.07, 0.50, 0.0, "odom"));
    ASSERT_EQ(handler.getInvertedPath().poses.size(), 1u);
    EXPECT_EQ(handler.getInversionLocale(), 2u);

    // Positive control: the same short stroke hands off on real arrival,
    // including a yaw error that legitimately uses the micro-cusp relaxation.
    handler.transformPath(makeYawPose(0.50 + direction * 0.11, 0.50, 0.34, "odom"));
    EXPECT_EQ(handler.getInversionLocale(), 0u);
  }
}

TEST(PathHandlerTests, Recorded39mmCurvedReverseReplanIsNotHandedOffAtStart)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(
    "recorded_39mm_reverse_replan");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // Baseline004 replans (invocations 1-3) began with this 39.157 mm curved
  // reverse stroke, then logged HANDOFF_MICRO within 0.32 ms at its start.
  // The next leg is forward, so the first edge is a real cusp boundary.
  const double start_x = 0.50;
  const double start_y = 0.50;
  const double start_yaw = -1.675515953694479;
  const double cusp_x = start_x + 0.0054495238039744;
  const double cusp_y = start_y + 0.0387762442504682;
  const double cusp_yaw = -1.7453292051898401;
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(start_x, start_y, start_yaw));
  path.poses.push_back(makeYawPose(cusp_x, cusp_y, cusp_yaw));
  path.poses.push_back(makeYawPose(
      cusp_x + 0.20 * std::cos(cusp_yaw),
      cusp_y + 0.20 * std::sin(cusp_yaw), cusp_yaw));
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 2u);
  ASSERT_NEAR(utils::pathLength(handler.getInvertedPath()), 0.0391573, 1e-5);
  const auto contains_cusp = [cusp_x, cusp_y](const nav_msgs::msg::Path & candidate) {
      for (const auto & pose : candidate.poses) {
        const auto & position = pose.pose.position;
        if (std::hypot(position.x - cusp_x, position.y - cusp_y) <= 1e-3) {
          return true;
        }
      }
      return false;
    };

  const auto at_replan_start = handler.transformPath(
    makeYawPose(start_x, start_y, -1.6883, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 2u)
    << "A tick-zero micro handoff must not discard the untraversed 39 mm stroke";
  ASSERT_GE(at_replan_start.poses.size(), 2u)
    << "The blocked setup must leave MPPI a positional progress target";
  EXPECT_TRUE(contains_cusp(at_replan_start))
    << "The blocked setup must retain the actual planner cusp, not only ghost poses";

  // A fresh planner response may preserve this cusp while refreshing the
  // same reverse setup. The update must not turn the untraversed leg into an
  // immediate handoff.
  handler.setPath(path);
  const auto after_same_cusp_replan = handler.transformPath(
    makeYawPose(start_x, start_y, -1.6883, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 2u)
    << "An equivalent replan must keep the 39 mm setup active";
  ASSERT_GE(after_same_cusp_replan.poses.size(), 2u)
    << "The equivalent replan must preserve a positional progress target";
  EXPECT_TRUE(contains_cusp(after_same_cusp_replan))
    << "The refreshed path must retain the actual planner cusp";

  // Positive control: once the robot has traversed the stroke to within the
  // configured 15 mm along-track remainder, the cusp may hand off normally.
  constexpr double remaining_m = 0.010;
  const double fraction = (0.0391573 - remaining_m) / 0.0391573;
  const auto near_cusp = makeYawPose(
    start_x + fraction * (cusp_x - start_x),
    start_y + fraction * (cusp_y - start_y), cusp_yaw, "odom");
  handler.transformPath(near_cusp);
  EXPECT_EQ(handler.getInversionLocale(), 0u)
    << "An actually traversed setup may hand off inside the along-track bound";
}

TEST(PathHandlerTests, TwoPoseMicroCuspRelaxesYawOnlyAfterAlongTrackArrival)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("two_pose_micro_cusp");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  node->declare_parameter("dummy.handoff_yaw_relax_per_cycle", rclcpp::ParameterValue(0.0));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // A 26 cm reverse positioning leg has two closely spaced samples at its
  // cusp. This makes the closest pre-cusp sample remain selected just before
  // arrival, exercising the two-pose micro-cusp yaw behavior explicitly.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.49, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.249, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.24, 0.50, 0.0));  // cusp
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));  // forward outgoing leg
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 4u);
  ASSERT_NEAR(handler.getInvertedPath().poses.back().pose.position.x, 0.24, 1e-4);

  // The short stroke is within the XY radius and only 6 cm from the cusp. The
  // nearest path point leaves two poses, so micro-cusp yaw relaxation is
  // active; the along-track guard alone must prevent this premature handoff.
  handler.transformPath(makeYawPose(0.30, 0.50, 0.34, "odom"));
  ASSERT_EQ(handler.getInvertedPath().poses.size(), 2u);
  EXPECT_EQ(handler.getInversionLocale(), 4u);

  // At this point the closest path pose is the final sample before the cusp,
  // leaving exactly two poses and only 5 mm along track. The 0.34 rad yaw error
  // exceeds the base 0.09 rad gate but is inside the micro-cusp 0.675 rad gate.
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(
      makeYawPose(0.245, 0.50, 0.34, "odom")));
  handler.transformPath(makeYawPose(0.245, 0.50, 0.34, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 0u)
    << "A traversed two-pose micro-cusp should retain relaxed yaw handoff";
}

TEST(PathHandlerTests, BlockedOnePoseSetupRetainsProgressTargetWithoutGhostExtension)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("blocked_setup_target");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.24, 0.50, 0.0));  // reverse setup cusp
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));  // forward outgoing leg
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 2u);

  const auto transformed = handler.transformPath(makeYawPose(0.30, 0.50, 0.34, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 2u)
    << "The 6 cm along-track remainder must block the cusp handoff";
  ASSERT_EQ(transformed.poses.size(), 2u)
    << "Without ghost extension, preserve a positional path segment for MPPI";
  EXPECT_NEAR(transformed.poses.front().pose.position.x, 0.30, 1e-4);
  EXPECT_NEAR(transformed.poses.back().pose.position.x, 0.24, 1e-4);
  EXPECT_NEAR(utils::pathLength(transformed), 0.06, 1e-4);

  // With a clear costmap and a configured ghost horizon, extension already
  // supplies the second target pose; do not prepend a duplicate robot anchor.
  PathHandlerWrapper ghost_handler;
  auto ghost_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("blocked_setup_ghost");
  ghost_node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  ghost_node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  ghost_node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  ghost_node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  ghost_node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  ghost_node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  ghost_node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.15));
  ghost_node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));
  ghost_node->declare_parameter("dummy.ghost_point_spacing", rclcpp::ParameterValue(0.05));
  auto ghost_costmap = makeConfiguredCostmapRos();
  ParametersHandler ghost_parameters(ghost_node);
  ghost_handler.initialize(
    ghost_node, "dummy", ghost_costmap, ghost_costmap->getTfBuffer(), &ghost_parameters);
  publishIdentityTf(ghost_node, ghost_costmap->getTfBuffer());
  ghost_handler.setPath(path);

  const auto ghost_transformed = ghost_handler.transformPath(
    makeYawPose(0.30, 0.50, 0.34, "odom"));
  EXPECT_EQ(ghost_handler.getInversionLocale(), 2u);
  ASSERT_GE(ghost_transformed.poses.size(), 2u);
  EXPECT_NEAR(ghost_transformed.poses.front().pose.position.x, 0.24, 1e-4)
    << "No robot anchor should be prepended when ghost extension succeeded";
  EXPECT_LT(ghost_transformed.poses[1].pose.position.x, 0.24)
    << "Successful reverse ghost extension should continue past the cusp";

  // If the extension is configured but its first point is lethal, it appends
  // nothing. The same fallback must still leave the real cusp as a positional
  // target, without ghosting through the obstacle.
  PathHandlerWrapper blocked_ghost_handler;
  auto blocked_ghost_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(
    "blocked_setup_lethal_ghost");
  blocked_ghost_node->declare_parameter(
    "dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  blocked_ghost_node->declare_parameter(
    "dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  blocked_ghost_node->declare_parameter(
    "dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  blocked_ghost_node->declare_parameter(
    "dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  blocked_ghost_node->declare_parameter(
    "dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  blocked_ghost_node->declare_parameter(
    "dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  blocked_ghost_node->declare_parameter(
    "dummy.min_inversion_horizon", rclcpp::ParameterValue(0.15));
  blocked_ghost_node->declare_parameter(
    "dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));
  blocked_ghost_node->declare_parameter(
    "dummy.ghost_point_spacing", rclcpp::ParameterValue(0.05));
  auto blocked_costmap = makeConfiguredCostmapRos();
  ParametersHandler blocked_parameters(blocked_ghost_node);
  blocked_ghost_handler.initialize(
    blocked_ghost_node, "dummy", blocked_costmap, blocked_costmap->getTfBuffer(),
    &blocked_parameters);
  publishIdentityTf(blocked_ghost_node, blocked_costmap->getTfBuffer());
  unsigned int lethal_mx, lethal_my;
  ASSERT_TRUE(blocked_costmap->getCostmap()->worldToMap(0.19, 0.50, lethal_mx, lethal_my));
  blocked_costmap->getCostmap()->setCost(
    lethal_mx, lethal_my, nav2_costmap_2d::LETHAL_OBSTACLE);
  blocked_ghost_handler.setPath(path);

  const auto blocked_ghost_transformed = blocked_ghost_handler.transformPath(
    makeYawPose(0.30, 0.50, 0.34, "odom"));
  EXPECT_EQ(blocked_ghost_handler.getInversionLocale(), 2u);
  ASSERT_EQ(blocked_ghost_transformed.poses.size(), 2u);
  EXPECT_NEAR(blocked_ghost_transformed.poses.front().pose.position.x, 0.30, 1e-4);
  EXPECT_NEAR(blocked_ghost_transformed.poses.back().pose.position.x, 0.24, 1e-4);
}

TEST(PathHandlerTests, NonCuspSingletonAtCostmapBoundaryDoesNotCreateChord)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("boundary_singleton_path");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  const auto * costmap = costmap_ros->getCostmap();
  const double east_edge = costmap->getOriginX() +
    static_cast<double>(costmap->getSizeInCellsX()) * costmap->getResolution();
  const double y = 0.50;
  const double first_in_bounds_x = east_edge - 0.40;
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(first_in_bounds_x, y, 0.0));
  path.poses.push_back(makeYawPose(east_edge + 0.20, y, 0.0));  // clipped local prefix
  path.poses.push_back(makeYawPose(east_edge + 0.40, y, 0.0));  // active cusp, outside
  path.poses.push_back(makeYawPose(east_edge - 0.10, y, 0.0));  // reverse outgoing segment
  path.poses.push_back(makeYawPose(east_edge - 0.30, y, 0.0));
  handler.setPath(path);
  ASSERT_GT(handler.getInversionLocale(), 0u);

  const auto transformed = handler.transformPath(
    makeYawPose(first_in_bounds_x + 0.05, y, 0.0, "odom"));
  ASSERT_EQ(transformed.poses.size(), 1u);
  EXPECT_NEAR(transformed.poses.front().pose.position.x, first_in_bounds_x, 1e-4)
    << "A non-cusp in-bounds singleton must not be connected directly to the robot";
}

TEST(PathHandlerTests, CurvedShortCuspApproachDoesNotCreateRobotChord)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("curved_cusp_approach");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.29, 0.56, 0.0));  // unconsumed bend, behind chord line
  path.poses.push_back(makeYawPose(0.24, 0.50, 0.0));  // active reverse cusp
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));  // forward outgoing leg
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);
  ASSERT_LT(utils::pathLength(handler.getInvertedPath()), 0.30)
    << "The curved negative must exercise the short-segment fallback guard";

  const auto transformed = handler.transformPath(makeYawPose(0.28, 0.50, 0.34, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 3u)
    << "Along-track progress must keep the active cusp from handing off";
  ASSERT_EQ(transformed.poses.size(), 1u);
  EXPECT_NEAR(transformed.poses.front().pose.position.x, 0.24, 1e-4);
  EXPECT_NEAR(transformed.poses.front().pose.position.y, 0.50, 1e-4);
  EXPECT_GT(std::hypot(
    transformed.poses.front().pose.position.x - 0.28,
    transformed.poses.front().pose.position.y - 0.50), 0.015)
    << "A curved remaining setup must not be replaced by a direct robot-to-cusp chord";
}

TEST(PathHandlerTests, RecordedCurvedReverseSetupRetainedAndLateralArrivalAllowed)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("recorded_short_setup");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // ros_dabbling_priv#112: first four poses of fdir032's 44.397 s /plan,
  // rigidly translated/rotated to start at (0.5, 0.5, 0). This historical
  // curve tests path semantics, not feasibility under today's robot limits.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.5, 0.5, 0.0));
  path.poses.push_back(makeYawPose(0.442695904, 0.505013527, -0.174532890));
  path.poses.push_back(makeYawPose(0.387133063, 0.519901466, -0.349065781));
  path.poses.push_back(makeYawPose(0.439266185, 0.495591238, -0.523598671));
  // Keep the outgoing leg nonterminal, as in the recording. Truncating at
  // four poses would instead invoke the separate terminal-stub absorption.
  path.poses.push_back(makeYawPose(0.612471266, 0.395591253, -0.523598671));
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);
  // Inversion locale is the first OUTGOING pose; it is excluded from this
  // segment. Including it would incorrectly measure a 0.173 m setup.
  ASSERT_EQ(handler.getInvertedPath().poses.size(), 3u);
  ASSERT_NEAR(utils::pathLength(handler.getInvertedPath()), 0.115046, 1e-5);
  ASSERT_LT(utils::pathLength(handler.getInvertedPath()), 0.15);
  handler.transformPath(makeYawPose(0.5, 0.5, 0.0, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 3u);
  ASSERT_GE(handler.getInvertedPath().poses.size(), 2u);
  EXPECT_LT(handler.getInvertedPath().poses[1].pose.position.x,
    handler.getInvertedPath().poses[0].pose.position.x);

  // Positive contrast: an actually consumed short segment, abeam of the cusp
  // with 3 cm lateral offset, must retain the established exhaustion escape.
  const auto cusp = path.poses[2];
  const double yaw = tf2::getYaw(cusp.pose.orientation);
  handler.transformPath(makeYawPose(
      cusp.pose.position.x + 0.03 * std::sin(yaw),
      cusp.pose.position.y - 0.03 * std::cos(yaw), yaw, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 0u);
}

TEST(PathHandlerTests, ReplannedShortReverseSetupRetainedAtSameCusp)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("replanned_short_setup");
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
  node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler parameters(node);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  const auto cusp = makeYawPose(0.387133063, 0.519901466, -0.349065781);
  const auto outgoing = makeYawPose(0.439266185, 0.495591238, -0.523598671);
  const auto tail = makeYawPose(0.612471266, 0.395591253, -0.523598671);

  // First receive and prune an older plan that ends at the same active cusp.
  // The subsequent plan's short reverse setup must remain usable across the
  // setPath() replan lifecycle, not only on a freshly constructed handler.
  nav_msgs::msg::Path previous_path;
  previous_path.header.frame_id = "map";
  previous_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  previous_path.poses.push_back(makeYawPose(0.46, 0.50, 0.0));
  previous_path.poses.push_back(cusp);
  previous_path.poses.push_back(outgoing);
  previous_path.poses.push_back(tail);
  handler.setPath(previous_path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);
  handler.transformPath(makeYawPose(0.50, 0.50, 0.0, "odom"));
  ASSERT_EQ(handler.getInversionLocale(), 3u);

  nav_msgs::msg::Path replanned_path;
  replanned_path.header.frame_id = "map";
  replanned_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  replanned_path.poses.push_back(makeYawPose(0.442695904, 0.505013527, -0.174532890));
  replanned_path.poses.push_back(cusp);
  replanned_path.poses.push_back(outgoing);
  replanned_path.poses.push_back(tail);
  handler.setPath(replanned_path);
  ASSERT_EQ(handler.getInversionLocale(), 3u);
  ASSERT_NEAR(utils::pathLength(handler.getInvertedPath()), 0.115046, 1e-5);

  handler.transformPath(makeYawPose(0.50, 0.50, 0.0, "odom"));
  EXPECT_EQ(handler.getInversionLocale(), 3u);
  ASSERT_GE(handler.getInvertedPath().poses.size(), 2u);
  EXPECT_LT(handler.getInvertedPath().poses[1].pose.position.x,
    handler.getInvertedPath().poses[0].pose.position.x);
}

TEST(PathHandlerTests, TerminalSegmentTwoPoseRetentionAndYawRunway)
{
  class YawTestGoalChecker : public nav2_core::GoalChecker
  {
public:
    YawTestGoalChecker(double xy_tol, double yaw_tol)
    : xy_tol_(xy_tol), yaw_tol_(yaw_tol) {}
    void initialize(
      const rclcpp_lifecycle::LifecycleNode::WeakPtr &,
      const std::string &,
      const std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) override {}
    void reset() override {}
    bool isGoalReached(
      const geometry_msgs::msg::Pose &,
      const geometry_msgs::msg::Pose &,
      const geometry_msgs::msg::Twist &) override {return false;}
    bool getTolerances(
      geometry_msgs::msg::Pose & pose_tolerance,
      geometry_msgs::msg::Twist &) override
    {
      pose_tolerance.position.x = xy_tol_;
      pose_tolerance.position.y = xy_tol_;
      pose_tolerance.orientation = makeYawPose(0.0, 0.0, yaw_tol_).pose.orientation;
      return true;
    }

private:
    double xy_tol_;
    double yaw_tol_;
  };

  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("term_runway_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.35));
  node->declare_parameter("dummy.ghost_max_extension", rclcpp::ParameterValue(0.20));
  node->declare_parameter("dummy.ghost_point_spacing", rclcpp::ParameterValue(0.05));
  node->declare_parameter("dummy.terminal_yaw_runway_min_yaw_error", rclcpp::ParameterValue(0.18));
  auto costmap_ros = makeConfiguredCostmapRos();
  ParametersHandler param_handler(node);

  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  publishIdentityTf(node, costmap_ros->getTfBuffer());

  // 1. Single-segment forward path ending at (0.50, 0.50, yaw=0.0).
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.30, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.45, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  handler.setPath(path);
  ASSERT_EQ(handler.getInversionLocale(), 0u);

  // Robot is at the goal XY (0.50, 0.50) with 0.35 rad yaw error (> 0.18 rad):
  // - 2-pose retention keeps [(0.45, 0.50), (0.50, 0.50)] so real path never collapses to 1 pose.
  // - Terminal yaw runway appends ghost poses along +X (x > 0.50) to pull yaw into alignment.
  auto unaligned_robot = makeYawPose(0.50, 0.50, 0.35, "odom");
  auto runway_plan = handler.transformPath(unaligned_robot);
  ASSERT_GT(runway_plan.poses.size(), 2u);
  EXPECT_GT(runway_plan.poses.back().pose.position.x, 0.50);

  // Once the robot is aligned (yaw=0.05 rad <= 0.18 rad), the ghost runway stops extending,
  // leaving the 2 retained real poses ending at x=0.50.
  auto aligned_robot = makeYawPose(0.50, 0.50, 0.05, "odom");
  auto aligned_plan = handler.transformPath(aligned_robot);
  EXPECT_EQ(aligned_plan.poses.size(), 2u);
  EXPECT_NEAR(aligned_plan.poses.back().pose.position.x, 0.50, 1e-4);

  // 2. GoalChecker yaw-cap case: set yaw_tol = 0.10 rad (< 0.18 / 0.72),
  // so capped threshold is 0.10 * 0.72 = 0.072 rad. A yaw error of 0.12 rad
  // (between 0.072 and 0.18) must extend the terminal runway.
  YawTestGoalChecker tight_yaw_checker(0.25, 0.10);
  handler.setPath(path);
  handler.setGoalChecker(&tight_yaw_checker);
  auto mid_yaw_plan = handler.transformPath(makeYawPose(0.50, 0.50, 0.12, "odom"));
  EXPECT_GT(mid_yaw_plan.poses.size(), 2u);
  EXPECT_GT(mid_yaw_plan.poses.back().pose.position.x, 0.50);

  // 3. Reverse terminal path: travel is along -X (0.50 -> 0.30) while nose orientation is 0.0 (+X).
  // Terminal yaw runway must extend opposite the nose direction (-X, x < 0.30).
  nav_msgs::msg::Path rev_terminal_path;
  rev_terminal_path.header.frame_id = "map";
  rev_terminal_path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  rev_terminal_path.poses.push_back(makeYawPose(0.35, 0.50, 0.0));
  rev_terminal_path.poses.push_back(makeYawPose(0.30, 0.50, 0.0));
  handler.setPath(rev_terminal_path);
  ASSERT_EQ(handler.getInversionLocale(), 0u);
  auto rev_runway_plan = handler.transformPath(makeYawPose(0.30, 0.50, 0.35, "odom"));
  ASSERT_GT(rev_runway_plan.poses.size(), 2u);
  EXPECT_LT(rev_runway_plan.poses.back().pose.position.x, 0.30);
}

// #102: the robot consumed the pre-cusp segment but finished 25 cm beside the cusp, outside
// inversion_xy_tolerance. Without the stranded handoff the segment never hands off; with it, the
// handoff fires after stranded_handoff_cycles consecutive consumed cycles inside the radius.
TEST(PathHandlerTests, StrandedHandoffFiresOnlyInsideRadiusAfterCycles)
{
  auto make_handler = [](double radius, const std::string & node_name,
    double prune_distance = 1.5) {
      auto handler = std::make_unique<PathHandlerWrapper>();
      auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(node_name);
      node->declare_parameter("dummy.prune_distance", rclcpp::ParameterValue(prune_distance));
      node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
      node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
      node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.15));
      node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
      node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
      node->declare_parameter("dummy.stranded_handoff_radius", rclcpp::ParameterValue(radius));
      node->declare_parameter("dummy.stranded_handoff_cycles", rclcpp::ParameterValue(3));
      auto costmap_ros = makeConfiguredCostmapRos();
      auto param_handler = std::make_shared<ParametersHandler>(node);
      auto tf_buffer = costmap_ros->getTfBuffer();
      handler->initialize(node, "dummy", costmap_ros, tf_buffer, param_handler.get());
      publishIdentityTf(node, costmap_ros->getTfBuffer());
      nav_msgs::msg::Path path;
      path.header.frame_id = "map";
      for (int i = 0; i <= 8; ++i) {
        // forward to the cusp (1.0, 0.5)
        path.poses.push_back(makeYawPose(0.2 + 0.1 * i, 0.5, 0.0));
      }
      for (int i = 1; i <= 4; ++i) {
        path.poses.push_back(makeYawPose(1.0 - 0.1 * i, 0.5, 0.0));  // reverse segment
      }
      handler->setPath(path);
      return std::make_tuple(std::move(handler), node, costmap_ros, param_handler);
    };

  // Disabled (radius 0): stays stranded indefinitely.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.0, "stranded_off_node");
    const unsigned int locale = handler->getInversionLocale();
    ASSERT_EQ(locale, 9u);
    for (int i = 0; i < 10; ++i) {
      handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    }
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
  // Enabled, 25 cm beside the cusp: hands off on the 3rd consumed cycle, not before.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_on_node");
    const unsigned int locale = handler->getInversionLocale();
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    EXPECT_EQ(handler->getInversionLocale(), locale);
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    EXPECT_EQ(handler->getInversionLocale(), 0u);  // reverse segment is the last one
  }
  // Enabled, but 40 cm from the cusp (outside the radius): no handoff.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_far_node");
    const unsigned int locale = handler->getInversionLocale();
    for (int i = 0; i < 10; ++i) {
      handler->transformPath(makeYawPose(1.0, 0.90, 0.0, "odom"));
    }
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
  // Enabled, inside the radius but the segment is not consumed (robot still approaching, about
  // 0.2 m of real path left): no handoff.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_unconsumed_node");
    const unsigned int locale = handler->getInversionLocale();
    for (int i = 0; i < 10; ++i) {
      handler->transformPath(makeYawPose(0.85, 0.75, 0.0, "odom"));
    }
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
  // Enabled, local plan clipped to one pose by a short prune_distance while 0.1-0.2 m of the
  // approach remains: not consumed, no handoff.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_clipped_node", 0.05);
    const unsigned int locale = handler->getInversionLocale();
    for (int i = 0; i < 10; ++i) {
      handler->transformPath(makeYawPose(0.85, 0.75, 0.0, "odom"));
    }
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
  // Enabled: a new plan (setPath) resets the count.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_setpath_node");
    nav_msgs::msg::Path path;
    path.header.frame_id = "map";
    for (int i = 0; i <= 8; ++i) {
      path.poses.push_back(makeYawPose(0.2 + 0.1 * i, 0.5, 0.0));
    }
    for (int i = 1; i <= 4; ++i) {
      path.poses.push_back(makeYawPose(1.0 - 0.1 * i, 0.5, 0.0));
    }
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->setPath(path);
    const unsigned int locale = handler->getInversionLocale();
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
  // Enabled: the count must be consecutive. Leaving the radius resets it.
  {
    auto [handler, node, costmap_ros, ph] = make_handler(0.35, "stranded_reset_node");
    const unsigned int locale = handler->getInversionLocale();
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.90, 0.0, "odom"));  // outside the radius: reset
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    handler->transformPath(makeYawPose(1.0, 0.75, 0.0, "odom"));
    EXPECT_EQ(handler->getInversionLocale(), locale);
  }
}

// Hand-off fail-fast (scratch/cusp_fail_fast/PLAN.md): forward segment along y = 0.5 to the cusp
// at (1.0, 0.5), then a reverse segment. Robot poses beside the cusp have consumed the segment.
namespace
{
nav_msgs::msg::Path makeFailFastPath(double x_shift = 0.0)
{
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 8; ++i) {
    path.poses.push_back(makeYawPose(0.2 + 0.1 * i + x_shift, 0.5, 0.0));
  }
  for (int i = 1; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(1.0 - 0.1 * i + x_shift, 0.5, 0.0));
  }
  return path;
}

struct FailFastSetup
{
  std::unique_ptr<PathHandlerWrapper> handler;
  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros;
  std::shared_ptr<ParametersHandler> param_handler;
};

FailFastSetup makeFailFastHandler(
  const std::string & node_name, bool enabled, double window_s = 0.5,
  double min_closing = 0.005, double max_s = 2.0, double stranded_radius = 0.0,
  double gate = 0.10)
{
  FailFastSetup s;
  s.handler = std::make_unique<PathHandlerWrapper>();
  s.node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(node_name);
  s.node->declare_parameter("dummy.prune_distance", rclcpp::ParameterValue(1.5));
  s.node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  s.node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  s.node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(gate));
  s.node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
  s.node->declare_parameter("dummy.exhausted_cusp_xy_tolerance", rclcpp::ParameterValue(gate));
  s.node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  s.node->declare_parameter(
    "dummy.stranded_handoff_radius", rclcpp::ParameterValue(stranded_radius));
  s.node->declare_parameter("dummy.stranded_handoff_cycles", rclcpp::ParameterValue(3));
  s.node->declare_parameter("dummy.handoff_fail_fast_enabled", rclcpp::ParameterValue(enabled));
  s.node->declare_parameter("dummy.handoff_fail_fast_window_s", rclcpp::ParameterValue(window_s));
  s.node->declare_parameter(
    "dummy.handoff_fail_fast_min_closing", rclcpp::ParameterValue(min_closing));
  s.node->declare_parameter("dummy.handoff_fail_fast_max_s", rclcpp::ParameterValue(max_s));
  s.costmap_ros = makeConfiguredCostmapRos();
  s.param_handler = std::make_shared<ParametersHandler>(s.node);
  s.handler->initialize(
    s.node, "dummy", s.costmap_ros, s.costmap_ros->getTfBuffer(), s.param_handler.get());
  publishIdentityTf(s.node, s.costmap_ros->getTfBuffer());
  s.handler->setTestTime(100.0);
  s.handler->setPath(makeFailFastPath());
  return s;
}

// One control tick at time t with the robot at (x, y, yaw).
void tick(PathHandlerWrapper & h, double t, double x, double y, double yaw = 0.0)
{
  h.setTestTime(100.0 + t);
  h.transformPath(makeYawPose(x, y, yaw, "odom"));
}
}  // namespace

// Disabled (default): a robot stranded 15 cm beside the cusp is left alone, as today.
TEST(PathHandlerFailFastTests, DisabledNeverThrows)
{
  auto s = makeFailFastHandler("ff_disabled_node", false);
  const unsigned int locale = s.handler->getInversionLocale();
  ASSERT_EQ(locale, 9u);
  for (int i = 0; i <= 50; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.1 * i, 1.0, 0.65));
  }
  EXPECT_EQ(s.handler->getInversionLocale(), locale);
}

// Enabled, no closing: fires one window (0.5 s) after the miss began, not one tick before.
TEST(PathHandlerFailFastTests, FiresOneWindowAfterLastImprovement)
{
  auto s = makeFailFastHandler("ff_timing_node", true);
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 0.50, 1.0, 0.65), nav2_core::InvalidPath);
}

// Closing faster than min_closing / window (5 mm / 0.5 s = 1 cm/s): 2 cm/s for 1.5 s, no throw.
TEST(PathHandlerFailFastTests, CreepAboveMinimumSpeedIsNotAborted)
{
  auto s = makeFailFastHandler("ff_creep_fast_node", true);
  for (int i = 0; i <= 30; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.70 - 0.001 * i)) << "tick " << i;
  }
}

// A slow approach with 3-tick pose holds (seen in the controller logs): 4 mm every 4th tick
// (2 cm/s on average) for 1.5 s, no throw.
TEST(PathHandlerFailFastTests, PoseHoldsInsideSlowApproachAreNotAborted)
{
  auto s = makeFailFastHandler("ff_hold_node", true);
  double y = 0.70;
  for (int i = 0; i <= 30; ++i) {
    if (i > 0 && i % 4 == 0) {
      y -= 0.004;
    }
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, y)) << "tick " << i;
  }
}

// Closing slower than the minimum speed (1 mm per 0.2 s = 0.5 cm/s): this is aborted, by design,
// one window after the last qualifying improvement (none yet at 0.5 s).
TEST(PathHandlerFailFastTests, CreepBelowMinimumSpeedIsAborted)
{
  auto s = makeFailFastHandler("ff_creep_slow_node", true);
  for (int i = 0; i < 10; ++i) {
    const double t = 0.05 * i;
    EXPECT_NO_THROW(tick(*s.handler, t, 1.0, 0.70 - 0.005 * t)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 0.50, 1.0, 0.70 - 0.005 * 0.50), nav2_core::InvalidPath);
}

// A robot that keeps just qualifying is still aborted at the hard cap.
TEST(PathHandlerFailFastTests, HardCapAbortsAQualifyingCreep)
{
  auto s = makeFailFastHandler("ff_cap_node", true, 0.5, 0.005, 1.0);
  for (int i = 0; i < 20; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.70 - 0.001 * i)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 1.0, 1.0, 0.70 - 0.020), nav2_core::InvalidPath);
}

// After a throw, a replan whose first cusp is the same one (same_active_cusp keeps other state)
// starts with a fresh timer: no abort on its first tick, and a full window before the next one.
TEST(PathHandlerFailFastTests, ReplanAfterAbortStartsFreshTimer)
{
  auto s = makeFailFastHandler("ff_replan_node", true);
  for (int i = 0; i < 10; ++i) {
    tick(*s.handler, 0.05 * i, 1.0, 0.65);
  }
  EXPECT_THROW(tick(*s.handler, 0.50, 1.0, 0.65), nav2_core::InvalidPath);
  s.handler->setPath(makeFailFastPath());  // same cusp
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.55 + 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 1.05, 1.0, 0.65), nav2_core::InvalidPath);
}

// Inside the XY gate but blocked on yaw (exhausted yaw relaxation's case): never a fail-fast.
TEST(PathHandlerFailFastTests, YawBlockInsideXyGateIsNotAMiss)
{
  auto s = makeFailFastHandler("ff_yaw_node", true);
  const unsigned int locale = s.handler->getInversionLocale();
  for (int i = 0; i <= 60; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.55, 1.2)) << "tick " << i;
  }
  EXPECT_EQ(s.handler->getInversionLocale(), locale);  // still blocked, still not aborted
}

// No cusp left (final segment): nothing for fail-fast to judge.
TEST(PathHandlerFailFastTests, NoCuspLeftNeverThrows)
{
  auto s = makeFailFastHandler("ff_nocusp_node", true);
  nav_msgs::msg::Path straight;
  straight.header.frame_id = "map";
  for (int i = 0; i <= 8; ++i) {
    straight.poses.push_back(makeYawPose(0.2 + 0.1 * i, 0.5, 0.0));
  }
  s.handler->setPath(straight);
  ASSERT_EQ(s.handler->getInversionLocale(), 0u);
  for (int i = 0; i <= 60; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
}

// Stranded handoff enabled: it owns misses inside its radius (hands off, no throw); fail-fast
// fires only beyond the radius.
TEST(PathHandlerFailFastTests, StrandedRadiusTakesPrecedence)
{
  {
    auto s = makeFailFastHandler("ff_stranded_in_node", true, 0.5, 0.005, 2.0, 0.20);
    // Ticks one window (0.5 s) apart: the window has run out by the 2nd tick, before the
    // stranded handoff's 3rd cycle, so only the stranded radius keeps fail-fast out.
    EXPECT_NO_THROW(tick(*s.handler, 0.0, 1.0, 0.65));
    EXPECT_NO_THROW(tick(*s.handler, 0.5, 1.0, 0.65));
    EXPECT_NO_THROW(tick(*s.handler, 1.0, 1.0, 0.65));
    EXPECT_EQ(s.handler->getInversionLocale(), 0u);  // stranded handed off on the 3rd cycle
  }
  {
    auto s = makeFailFastHandler("ff_stranded_out_node", true, 0.5, 0.005, 2.0, 0.20);
    for (int i = 0; i < 10; ++i) {
      EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.75)) << "tick " << i;
    }
    EXPECT_THROW(tick(*s.handler, 0.50, 1.0, 0.75), nav2_core::InvalidPath);
  }
}

// A new path with a different cusp, and a failed pose transform, each restart the miss timer.
TEST(PathHandlerFailFastTests, NewCuspAndTransformFailureResetTimer)
{
  {
    auto s = makeFailFastHandler("ff_reset_path_node", true);
    for (int i = 0; i < 9; ++i) {
      tick(*s.handler, 0.05 * i, 1.0, 0.65);
    }
    s.handler->setPath(makeFailFastPath(0.2));  // cusp moves to (1.2, 0.5)
    for (int i = 0; i < 10; ++i) {
      EXPECT_NO_THROW(tick(*s.handler, 0.45 + 0.05 * i, 1.2, 0.65)) << "tick " << i;
    }
    EXPECT_THROW(tick(*s.handler, 0.95, 1.2, 0.65), nav2_core::InvalidPath);
  }
  {
    auto s = makeFailFastHandler("ff_reset_tf_node", true);
    for (int i = 0; i < 9; ++i) {
      tick(*s.handler, 0.05 * i, 1.0, 0.65);
    }
    // Make transformToGlobalPlanFrame() throw (empty segment), then restore the segment.
    const nav_msgs::msg::Path consumed = s.handler->getInvertedPath();
    s.handler->setGlobalPlanUpToInversion(nav_msgs::msg::Path());
    s.handler->setTestTime(100.45);
    EXPECT_THROW(
      s.handler->transformPath(makeYawPose(1.0, 0.65, 0.0, "odom")), nav2_core::InvalidPath);
    s.handler->setGlobalPlanUpToInversion(consumed);
    for (int i = 0; i < 10; ++i) {
      EXPECT_NO_THROW(tick(*s.handler, 0.50 + 0.05 * i, 1.0, 0.65)) << "tick " << i;
    }
    EXPECT_THROW(tick(*s.handler, 1.00, 1.0, 0.65), nav2_core::InvalidPath);
  }
}

// The hand-off geometry the log lines print: along / sideways against a hand-computed pose.
TEST(PathHandlerFailFastTests, HandoffCheckFieldsMatchHandComputedPose)
{
  auto s = makeFailFastHandler("ff_fields_node", true);
  // Forward segment, cusp at (1.0, 0.5) heading +x. Robot at (0.95, 0.53): 5 cm to go, 3 cm left.
  HandoffCheck check;
  s.handler->isWithinInversionTolerancesCheck(makeYawPose(0.95, 0.53, 0.0), check);
  EXPECT_NEAR(check.along, 0.05, 1e-6);
  EXPECT_NEAR(check.cross, 0.03, 1e-6);
  EXPECT_NEAR(check.distance, std::hypot(0.05, 0.03), 1e-6);
  EXPECT_NEAR(check.yaw_error, 0.0, 1e-6);
  EXPECT_NEAR(check.active_xy_tol, 0.10, 1e-6);
  EXPECT_STREQ(check.gate, "normal");
}

// A bare handler (no initialize, no clock) never fires and never crashes.
TEST(PathHandlerFailFastTests, NoClockNeverThrows)
{
  PathHandlerWrapper handler;
  HandoffCheck check;
  check.distance = 0.5;
  check.active_xy_tol = 0.1;
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(handler.checkHandoffFailFastWrapper(makeYawPose(0.0, 0.0, 0.0), check, true));
  }
}

// A miss improved once, then stalled: it fires one window after that improvement, not at the cap,
// and jitter below the first distance (but not below the new best) does not re-arm it.
TEST(PathHandlerFailFastTests, ImproveThenStallFiresOneWindowLater)
{
  auto s = makeFailFastHandler("ff_improve_stall_node", true, 0.5, 0.005, 5.0);
  EXPECT_NO_THROW(tick(*s.handler, 0.0, 1.0, 0.70));
  EXPECT_NO_THROW(tick(*s.handler, 0.05, 1.0, 0.69));  // 1 cm closer: window restarts
  for (int i = 2; i < 11; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.69 - 0.0001 * (i % 2))) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 0.55, 1.0, 0.69), nav2_core::InvalidPath);
}

// Miss state left by an earlier goal on the same cusp (no throw: cancel, timeout, goal reached)
// must not fire on the new goal's first tick; the new goal gets a fresh window.
TEST(PathHandlerFailFastTests, StaleMissFromEarlierGoalStartsFresh)
{
  auto s = makeFailFastHandler("ff_stale_goal_node", true);
  for (int i = 0; i < 5; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.65));
  }
  s.handler->setPath(makeFailFastPath());  // same cusp: same_active_cusp keeps other state
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 60.0 + 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 60.5, 1.0, 0.65), nav2_core::InvalidPath);
}

// ROS time going backwards (sim reset, bag loop) restarts the miss instead of stalling it.
TEST(PathHandlerFailFastTests, BackwardTimeStartsFreshMiss)
{
  auto s = makeFailFastHandler("ff_backward_time_node", true);
  for (int i = 0; i < 5; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 10.0 + 0.05 * i, 1.0, 0.65));
  }
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 5.0 + 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 5.5, 1.0, 0.65), nav2_core::InvalidPath);
}

// With min_closing 0 an unchanged distance is not closing: a stationary robot still fires at
// one window, not at the hard cap.
TEST(PathHandlerFailFastTests, ZeroMinClosingStationaryFiresAtWindow)
{
  auto s = makeFailFastHandler("ff_zero_closing_node", true, 0.5, 0.0, 5.0);
  for (int i = 0; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 1.0, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 0.50, 1.0, 0.65), nav2_core::InvalidPath);
}

// An improvement first seen on or after the deadline cannot renew an expired window.
TEST(PathHandlerFailFastTests, LateImprovementDoesNotRenewExpiredWindow)
{
  auto s = makeFailFastHandler("ff_late_improve_node", true, 0.5, 0.005, 5.0);
  EXPECT_NO_THROW(tick(*s.handler, 0.0, 1.0, 0.70));
  EXPECT_NO_THROW(tick(*s.handler, 0.45, 1.0, 0.70));  // inside the window, no closing
  EXPECT_THROW(tick(*s.handler, 0.55, 1.0, 0.69), nav2_core::InvalidPath);  // 1 cm, too late
}

// A replan that keeps the cusp but moves it 4 cm rebases the closing baseline: the shift alone
// (5.2 mm closer to the new pose) is not an improvement, so the window is not renewed.
TEST(PathHandlerFailFastTests, ReplanMovingSameCuspRebasesClosing)
{
  auto s = makeFailFastHandler("ff_rebase_node", true, 0.5, 0.005, 5.0);
  for (int i = 0; i < 6; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 0.96, 0.65)) << "tick " << i;
  }
  s.handler->setPath(makeFailFastPath(-0.04));  // cusp (1.0, 0.5) -> (0.96, 0.5): same cusp
  for (int i = 6; i < 10; ++i) {
    EXPECT_NO_THROW(tick(*s.handler, 0.05 * i, 0.96, 0.65)) << "tick " << i;
  }
  EXPECT_THROW(tick(*s.handler, 0.50, 0.96, 0.65), nav2_core::InvalidPath);
}

// Unchanged replans before every tick do not rebase: closing progress is still credited.
TEST(PathHandlerFailFastTests, UnchangedReplansKeepCreditingClosing)
{
  auto s = makeFailFastHandler("ff_unchanged_replan_node", true, 0.5, 0.005, 5.0);
  for (int i = 0; i <= 15; ++i) {
    s.handler->setPath(makeFailFastPath());
    EXPECT_NO_THROW(tick(*s.handler, 0.1 * i, 1.0, 0.75 - 0.006 * i)) << "tick " << i;
  }
}

// A same-cusp replan with no miss in progress leaves no rebase pending: a real closing move on
// the new miss's second tick still counts and renews the window.
TEST(PathHandlerFailFastTests, ReplanWithoutMissLeavesNoRebase)
{
  auto s = makeFailFastHandler("ff_no_rebase_node", true, 0.5, 0.005, 5.0);
  s.handler->setPath(makeFailFastPath());  // same cusp, no miss yet
  EXPECT_NO_THROW(tick(*s.handler, 0.0, 1.0, 0.70));
  EXPECT_NO_THROW(tick(*s.handler, 0.30, 1.0, 0.69));  // 1 cm closer: window restarts
  EXPECT_NO_THROW(tick(*s.handler, 0.60, 1.0, 0.69));
  EXPECT_THROW(tick(*s.handler, 0.80, 1.0, 0.69), nav2_core::InvalidPath);
}

// Side uses of the hand-off gate: at -1 they follow inversion_xy_tolerance (today's behaviour);
// set explicitly, they take over and stop moving with the gate.
namespace
{
FailFastSetup makeSideUseHandler(
  const std::string & node_name, double gate, double micro = -1.0, double stub = -1.0,
  double anchor = -1.0)
{
  FailFastSetup s;
  s.handler = std::make_unique<PathHandlerWrapper>();
  s.node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(node_name);
  s.node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  s.node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  s.node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(gate));
  s.node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.35));
  s.node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
  s.node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(2.5));
  s.node->declare_parameter("dummy.micro_cusp_xy_tolerance", rclcpp::ParameterValue(micro));
  s.node->declare_parameter("dummy.terminal_stub_xy_tolerance", rclcpp::ParameterValue(stub));
  s.node->declare_parameter("dummy.progress_anchor_xy_tolerance", rclcpp::ParameterValue(anchor));
  s.costmap_ros = makeConfiguredCostmapRos();
  s.param_handler = std::make_shared<ParametersHandler>(s.node);
  s.handler->initialize(
    s.node, "dummy", s.costmap_ros, s.costmap_ros->getTfBuffer(), s.param_handler.get());
  publishIdentityTf(s.node, s.costmap_ros->getTfBuffer());
  return s;
}

// 12 cm forward segment (4 poses) to a cusp at (0.62, 0.5), then a reverse leg.
nav_msgs::msg::Path makeShortSegmentPath()
{
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 3; ++i) {
    path.poses.push_back(makeYawPose(0.50 + 0.04 * i, 0.5, 0.0));
  }
  for (int i = 1; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.62 - 0.1 * i, 0.5, 0.0));
  }
  return path;
}

// Office #16 terminal cusp with a 4.2 cm goal-snap stub (as TerminalGoalSnapMicroStubIsAbsorbed).
nav_msgs::msg::Path makeTerminalStubPath()
{
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.703, 0.340, -1.969));
  path.poses.push_back(makeYawPose(0.758, 0.436, -1.805));
  path.poses.push_back(makeYawPose(0.777, 0.533, -1.724));
  path.poses.push_back(makeYawPose(0.782, 0.582, -1.646));  // cusp
  path.poses.push_back(makeYawPose(0.780, 0.540, -M_PI_2));  // 4.2 cm stub
  return path;
}
}  // namespace

TEST(PathHandlerSideUseTests, UnsetFollowsGateSetTakesOver)
{
  auto s = makeSideUseHandler("side_helper_node", 0.10);
  EXPECT_NEAR(s.handler->sideUseXyToleranceWrapper(-1.0), 0.10, 1e-6);
  EXPECT_NEAR(s.handler->sideUseXyToleranceWrapper(0.15), 0.15, 1e-12);
  EXPECT_NEAR(s.handler->sideUseXyToleranceWrapper(0.0), 0.0, 1e-12);
}

TEST(PathHandlerSideUseTests, MicroCuspTest)
{
  // 12 cm segment: micro only when the micro tolerance is >= 0.12 m.
  const auto robot = makeYawPose(0.62, 0.5, 0.0);
  {  // gate 0.15, unset: micro, as today
    auto s = makeSideUseHandler("side_micro_a_node", 0.15);
    s.handler->setPath(makeShortSegmentPath());
    HandoffCheck c;
    s.handler->isWithinInversionTolerancesCheck(robot, c);
    EXPECT_STREQ(c.gate, "micro");
  }
  {  // gate 0.10, unset: follows the gate, no longer micro
    auto s = makeSideUseHandler("side_micro_b_node", 0.10);
    s.handler->setPath(makeShortSegmentPath());
    HandoffCheck c;
    s.handler->isWithinInversionTolerancesCheck(robot, c);
    EXPECT_STREQ(c.gate, "normal");
  }
  {  // gate 0.10, pinned at 0.15: micro again
    auto s = makeSideUseHandler("side_micro_c_node", 0.10, 0.15);
    s.handler->setPath(makeShortSegmentPath());
    HandoffCheck c;
    s.handler->isWithinInversionTolerancesCheck(robot, c);
    EXPECT_STREQ(c.gate, "micro");
  }
}

TEST(PathHandlerSideUseTests, TerminalStubGoalDistance)
{
  // The stub's goal is 4.2 cm from the cusp: absorbed (cusp yaw snapped to -90 deg) only when the
  // stub tolerance is >= 0.042 m.
  auto cusp_yaw = [](PathHandlerWrapper & h) {
      return tf2::getYaw(h.getInvertedPath().poses.back().pose.orientation);
    };
  {  // gate 0.03, unset: not absorbed
    auto s = makeSideUseHandler("side_stub_a_node", 0.03);
    s.handler->setPath(makeTerminalStubPath());
    EXPECT_NEAR(cusp_yaw(*s.handler), -1.646, 1e-3);
  }
  {  // gate 0.03, pinned at 0.15: absorbed
    auto s = makeSideUseHandler("side_stub_b_node", 0.03, -1.0, 0.15);
    s.handler->setPath(makeTerminalStubPath());
    EXPECT_NEAR(cusp_yaw(*s.handler), -M_PI_2, 1e-4);
  }
  {  // gate 0.15, unset: absorbed, as today
    auto s = makeSideUseHandler("side_stub_c_node", 0.15);
    s.handler->setPath(makeTerminalStubPath());
    EXPECT_NEAR(cusp_yaw(*s.handler), -M_PI_2, 1e-4);
  }
}

TEST(PathHandlerSideUseTests, ProgressAnchorRadius)
{
  // Robot 6 cm short of a one-pose reverse setup cusp (as
  // BlockedOnePoseSetupRetainsProgressTargetWithoutGhostExtension): the progress anchor (robot
  // pose prepended, 2 poses) is added only when the anchor radius is >= 0.06 m.
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  path.poses.push_back(makeYawPose(0.24, 0.50, 0.0));  // reverse setup cusp
  path.poses.push_back(makeYawPose(0.50, 0.50, 0.0));
  auto run = [&](const std::string & name, double gate, double anchor) {
      PathHandlerWrapper handler;
      auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(name);
      node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
      node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(gate));
      node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.09));
      node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.30));
      node->declare_parameter("dummy.micro_cusp_yaw_scale", rclcpp::ParameterValue(7.5));
      node->declare_parameter("dummy.cusp_along_track_threshold", rclcpp::ParameterValue(0.015));
      node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
      node->declare_parameter(
        "dummy.progress_anchor_xy_tolerance", rclcpp::ParameterValue(anchor));
      auto costmap_ros = makeConfiguredCostmapRos();
      ParametersHandler parameters(node);
      handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &parameters);
      publishIdentityTf(node, costmap_ros->getTfBuffer());
      handler.setPath(path);
      const auto transformed = handler.transformPath(makeYawPose(0.30, 0.50, 0.34, "odom"));
      EXPECT_EQ(handler.getInversionLocale(), 2u) << name;
      return transformed.poses.size();
    };
  EXPECT_EQ(run("side_anchor_a_node", 0.15, -1.0), 2u) << "gate 0.15, unset: anchor, as today";
  EXPECT_EQ(run("side_anchor_b_node", 0.05, -1.0), 1u) << "gate 0.05, unset: follows the gate";
  EXPECT_EQ(run("side_anchor_c_node", 0.05, 0.15), 2u) << "gate 0.05, pinned 0.15: anchor";
}

// ---------------------------------------------------------------------------------------------
// One-step strokes at a cusp handoff (ros_dabbling_priv#631). A stroke of a single plan step
// between two cusps (Smac: one 3.9 cm primitive) used to be cut away by the handoff prune, so
// removePosesAfterFirstInversion found no inversion and the planned gear change vanished with
// no log line. keep_one_step_strokes (GENERIC, default false) keeps the cusp pose so the stroke
// becomes the active segment; a collinear back-and-forth stub is dropped with a log line.
// ---------------------------------------------------------------------------------------------
namespace
{
// Captures every formatted log message while alive (the [HANDOFF_STROKE_*] lines are the only
// observable of a dropped stroke: the segment itself looks exactly as it did before the fix).
class LogCapture
{
public:
  LogCapture()
  {
    std::lock_guard<std::mutex> lock(mutex());
    messages().clear();
    previous_ = rcutils_logging_get_output_handler();
    rcutils_logging_set_output_handler(&LogCapture::handler);
  }
  ~LogCapture() {rcutils_logging_set_output_handler(previous_);}

  bool contains(const std::string & a, const std::string & b = "") const
  {
    std::lock_guard<std::mutex> lock(mutex());
    for (const auto & m : messages()) {
      if (m.find(a) != std::string::npos && (b.empty() || m.find(b) != std::string::npos)) {
        return true;
      }
    }
    return false;
  }

  std::string dump() const
  {
    std::lock_guard<std::mutex> lock(mutex());
    std::string out;
    for (const auto & m : messages()) {
      if (m.find("HANDOFF") != std::string::npos) {
        out += m + "\n";
      }
    }
    return out;
  }

private:
  static std::mutex & mutex()
  {
    static std::mutex m;
    return m;
  }
  static std::vector<std::string> & messages()
  {
    static std::vector<std::string> v;
    return v;
  }
  static void handler(
    const rcutils_log_location_t *, int, const char *, rcutils_time_point_value_t,
    const char * format, va_list * args)
  {
    va_list copy;
    va_copy(copy, *args);
    char buf[1024];
    std::vsnprintf(buf, sizeof(buf), format, copy);
    va_end(copy);
    std::lock_guard<std::mutex> lock(mutex());
    messages().emplace_back(buf);
  }
  rcutils_logging_output_handler_t previous_;
};

struct StrokeSetup
{
  std::unique_ptr<PathHandlerWrapper> handler;
  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros;
  std::shared_ptr<ParametersHandler> param_handler;
};

// keep < 0: leave keep_one_step_strokes undeclared (the C++ default applies).
// yaw_tol / lat_tol: nullopt leaves the straight-stub tolerance undeclared (C++ default).
// (Not a NaN sentinel: this package builds with -ffast-math, which folds std::isnan to false.)
StrokeSetup makeStrokeHandler(
  const std::string & node_name, int keep,
  std::optional<double> yaw_tol = std::nullopt,
  std::optional<double> lat_tol = std::nullopt,
  const std::vector<rclcpp::Parameter> & extra = {})
{
  StrokeSetup s;
  s.handler = std::make_unique<PathHandlerWrapper>();
  s.node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(node_name);
  s.node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  s.node->declare_parameter("dummy.enforce_path_inversion", rclcpp::ParameterValue(true));
  s.node->declare_parameter("dummy.inversion_xy_tolerance", rclcpp::ParameterValue(0.05));
  s.node->declare_parameter("dummy.inversion_yaw_tolerance", rclcpp::ParameterValue(0.40));
  s.node->declare_parameter("dummy.micro_cusp_length_threshold", rclcpp::ParameterValue(0.01));
  s.node->declare_parameter("dummy.min_inversion_horizon", rclcpp::ParameterValue(0.0));
  if (keep >= 0) {
    s.node->declare_parameter("dummy.keep_one_step_strokes", rclcpp::ParameterValue(keep > 0));
  }
  if (yaw_tol) {
    s.node->declare_parameter(
      "dummy.one_step_stroke_straight_yaw_tolerance", rclcpp::ParameterValue(*yaw_tol));
  }
  if (lat_tol) {
    s.node->declare_parameter(
      "dummy.one_step_stroke_straight_lateral_tolerance", rclcpp::ParameterValue(*lat_tol));
  }
  for (const auto & p : extra) {
    s.node->declare_parameter(p.get_name(), p.get_parameter_value());
  }
  s.costmap_ros = makeConfiguredCostmapRos();
  s.param_handler = std::make_shared<ParametersHandler>(s.node);
  s.handler->initialize(
    s.node, "dummy", s.costmap_ros, s.costmap_ros->getTfBuffer(), s.param_handler.get());
  publishIdentityTf(s.node, s.costmap_ros->getTfBuffer());
  return s;
}

// Smac-like turn-in shuffle: forward to a cusp C at (0.60, 0.50), ONE 3.9 cm reverse step R
// with a one-bin (5 deg) heading change, then forward again. Both R and the next pose N are
// cusps in the dot-product sense used by utils::findFirstPathInversion.
constexpr double kStep = 0.039;
constexpr double kBin = 0.0873;  // one 72-bin heading step of Smac
nav_msgs::msg::Path makeOneStepTurningStrokePath()
{
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.40 + 0.05 * i, 0.50, 0.0));  // idx 4 = cusp C
  }
  path.poses.push_back(makeYawPose(0.60 - kStep, 0.5017, kBin));    // idx 5 = R (reverse)
  for (int i = 1; i <= 5; ++i) {                                     // idx 6.. forward from R
    path.poses.push_back(makeYawPose(
        0.60 - kStep + i * kStep * std::cos(kBin), 0.5017 + i * kStep * std::sin(kBin), kBin));
  }
  return path;
}

// Straight back-and-forth stub: the same shuffle with zero heading change and zero lateral
// offset. N lands back on C: driving it only adds two gear changes.
nav_msgs::msg::Path makeOneStepStraightStubPath()
{
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.40 + 0.05 * i, 0.50, 0.0));  // idx 4 = cusp C
  }
  path.poses.push_back(makeYawPose(0.60 - kStep, 0.50, 0.0));       // idx 5 = R
  for (int i = 0; i <= 4; ++i) {                                     // idx 6 = N (= C), forward
    path.poses.push_back(makeYawPose(0.60 + i * kStep, 0.50, 0.0));
  }
  return path;
}
}  // namespace

// Flag off (C++ default): the parameter exists and is false, the stroke is dropped exactly as
// before (no inversion left), and the drop is now logged with the rule that dropped it.
TEST(PathHandlerOneStepStrokeTests, DefaultOffDropsStrokeAsBeforeAndLogsIt)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_default_node", -1);
  rclcpp::Parameter keep;
  ASSERT_TRUE(s.node->get_parameter("dummy.keep_one_step_strokes", keep))
    << "keep_one_step_strokes must be declared by PathHandler::initialize";
  EXPECT_FALSE(keep.as_bool()) << "new fork behaviour defaults to false";

  s.handler->setPath(makeOneStepTurningStrokePath());
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));  // robot at C: handoff
  EXPECT_EQ(s.handler->getInversionLocale(), 0u) << "flag off: old behaviour, stroke dropped";
  ASSERT_FALSE(s.handler->getGlobalPlan().poses.empty());
  EXPECT_NEAR(s.handler->getGlobalPlan().poses.front().pose.position.x, 0.60 - kStep, 1e-6)
    << "flag off: the stock handoff cut starts the plan at R, the cusp C is cut away";
  EXPECT_TRUE(log.contains("[HANDOFF_STROKE_DROP]", "rule=keep_one_step_strokes_off"))
    << log.dump();
}

// Flag on: the 1-step reverse stroke becomes the active segment [C, R] with an inversion, and
// the handoff at R then moves on to the forward segment after it.
TEST(PathHandlerOneStepStrokeTests, FlagOnKeepsTurningOneStepStroke)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_keep_node", 1);
  s.handler->setPath(makeOneStepTurningStrokePath());
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);

  auto transformed = s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  const auto & seg = s.handler->getInvertedPath().poses;
  ASSERT_EQ(seg.size(), 2u);
  EXPECT_NEAR(seg.front().pose.position.x, 0.60, 1e-6) << "segment starts at the cusp C";
  EXPECT_NEAR(seg.back().pose.position.x, 0.60 - kStep, 1e-6) << "and ends at the stroke R";
  ASSERT_FALSE(transformed.poses.empty());
  EXPECT_NEAR(transformed.poses.back().pose.position.x, 0.60 - kStep, 1e-6)
    << "the controller's local plan contains the reverse step";
  EXPECT_TRUE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
  EXPECT_NEAR(s.handler->getGlobalPlan().poses.front().pose.position.x, 0.60, 1e-6)
    << "flag on: the handoff cut keeps the cusp C as the first plan pose";

  // Next cycle, robot still at C (inside R's xy gate): the along-track guard must hold the
  // stroke, not hand it off without motion.
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << "no second handoff before the stroke is driven";

  // Drive the stroke: at R the next handoff hands over to the forward segment after it.
  s.handler->transformPath(makeYawPose(0.60 - kStep, 0.5017, kBin, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
  ASSERT_FALSE(s.handler->getInvertedPath().poses.empty());
  EXPECT_GT(s.handler->getInvertedPath().poses.back().pose.position.x, 0.70)
    << "after the stroke the segment runs forward to the goal";
}

// Straight stub, flag on, default tolerances: a collinear back-and-forth stub buys nothing and
// is dropped, with a log line that names the straight_stub rule. With the straight-stub rule
// disabled (negative tolerance) the same stub is driven.
TEST(PathHandlerOneStepStrokeTests, FlagOnDropsStraightStubWithLogUnlessRuleDisabled)
{
  {
    LogCapture log;
    auto s = makeStrokeHandler("one_step_straight_drop_node", 1);
    s.handler->setPath(makeOneStepStraightStubPath());
    ASSERT_EQ(s.handler->getInversionLocale(), 5u);
    s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
    EXPECT_EQ(s.handler->getInversionLocale(), 0u) << "straight stub dropped";
    EXPECT_TRUE(log.contains("[HANDOFF_STROKE_DROP]", "rule=straight_stub")) << log.dump();
    EXPECT_FALSE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
  }
  {
    LogCapture log;
    auto s = makeStrokeHandler("one_step_straight_keep_node", 1, -1.0, -1.0);
    s.handler->setPath(makeOneStepStraightStubPath());
    s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
    EXPECT_EQ(s.handler->getInversionLocale(), 2u) << "rule disabled: every 1-step stroke driven";
    ASSERT_EQ(s.handler->getInvertedPath().poses.size(), 2u);
    EXPECT_NEAR(
      s.handler->getInvertedPath().poses.back().pose.position.x, 0.60 - kStep, 1e-6);
    EXPECT_TRUE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
  }
}

// The straight-stub rule needs BOTH heading and lateral offset inside tolerance: a stub with
// zero heading change but a lateral offset beyond the lateral tolerance is driven.
TEST(PathHandlerOneStepStrokeTests, LateralOffsetAloneKeepsStroke)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_lateral_node", 1, 0.01, 0.002);
  auto path = makeOneStepStraightStubPath();
  for (size_t i = 5; i < path.poses.size(); ++i) {
    path.poses[i].pose.position.y += 0.005;  // R and everything after: 5 mm to the left
  }
  s.handler->setPath(path);
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  EXPECT_TRUE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
}

// Dynamic parameter: keep_one_step_strokes set at runtime takes effect on the next handoff
// (path_handler params use ParametersHandler's dynamic callback like every other param).
TEST(PathHandlerOneStepStrokeTests, DynamicParameterEnablesKeep)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_dynamic_node", 0);
  s.param_handler->start();  // registers the on-set-parameters callback, as the controller does
  auto result = s.node->set_parameters_atomically(
    {rclcpp::Parameter("dummy.keep_one_step_strokes", true)});
  ASSERT_TRUE(result.successful) << result.reason;
  s.handler->setPath(makeOneStepTurningStrokePath());
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
}

// A kept stroke must still collapse to [R] once the robot is at its end, so the exhausted gate
// can release a robot that finished the stroke beside R (outside the normal xy gate). Pinning
// the cusp pose there (two_pose_post_cusp_segment_) would hold [C, R] and block it forever.
TEST(PathHandlerOneStepStrokeTests, KeptStrokeEndedBesideEndIsReleasedByExhaustedGate)
{
  LogCapture log;
  auto s = makeStrokeHandler(
    "one_step_exhausted_node", 1, std::nullopt, std::nullopt,
    {rclcpp::Parameter("dummy.exhausted_cusp_xy_tolerance", 0.30)});
  s.handler->setPath(makeOneStepTurningStrokePath());
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  ASSERT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();

  // Stroke finished 8 cm to the side of R (beyond the 5 cm gate, inside the 30 cm exhausted one).
  const double side = 0.08;
  s.handler->transformPath(makeYawPose(
      0.60 - kStep - side * std::sin(kBin), 0.5017 + side * std::cos(kBin), kBin, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 0u)
    << "exhausted gate releases the consumed stroke\n" << log.dump();
}

// The straight-stub rule needs BOTH tolerances: a heading change alone (zero lateral offset)
// keeps the stroke.
TEST(PathHandlerOneStepStrokeTests, HeadingChangeAloneKeepsStroke)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_heading_node", 1);
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.40 + 0.05 * i, 0.50, 0.0));  // idx 4 = cusp C
  }
  path.poses.push_back(makeYawPose(0.60 - kStep, 0.50, kBin));      // R: on C's line, turned
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.60 + i * kStep, 0.50, kBin));
  }
  s.handler->setPath(path);
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  EXPECT_TRUE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
}

// Two one-step strokes in a row (reverse 1 step, forward 1 step, then a longer reverse leg):
// each handoff keeps the next one-step stroke, so both gear changes are driven.
TEST(PathHandlerOneStepStrokeTests, ConsecutiveOneStepStrokesAreEachKept)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_consecutive_node", 1);
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.40 + 0.05 * i, 0.50, 0.0));  // idx 4 = cusp C
  }
  const double rx = 0.60 - kStep, ry = 0.5017;
  path.poses.push_back(makeYawPose(rx, ry, kBin));                   // idx 5 = R (reverse)
  const double nx = rx + kStep * std::cos(2 * kBin), ny = ry + kStep * std::sin(2 * kBin);
  path.poses.push_back(makeYawPose(nx, ny, 2 * kBin));               // idx 6 = N (forward)
  for (int i = 1; i <= 4; ++i) {                                     // reverse leg from N
    path.poses.push_back(makeYawPose(
        nx - i * kStep * std::cos(3 * kBin), ny - i * kStep * std::sin(3 * kBin), 3 * kBin));
  }
  s.handler->setPath(path);
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);

  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));      // handoff at C
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  ASSERT_FALSE(s.handler->getInvertedPath().poses.empty());
  EXPECT_NEAR(s.handler->getInvertedPath().poses.back().pose.position.x, rx, 1e-6);

  s.handler->transformPath(makeYawPose(rx, ry, kBin, "odom"));         // handoff at R
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  ASSERT_FALSE(s.handler->getInvertedPath().poses.empty());
  EXPECT_NEAR(s.handler->getInvertedPath().poses.back().pose.position.x, nx, 1e-6)
    << "the forward one-step stroke R->N is the active segment";

  s.handler->transformPath(makeYawPose(nx, ny, 2 * kBin, "odom"));     // handoff at N
  EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
  ASSERT_FALSE(s.handler->getInvertedPath().poses.empty());
  EXPECT_NEAR(
    s.handler->getInvertedPath().poses.back().pose.position.x,
    nx - 4 * kStep * std::cos(3 * kBin), 1e-6) << "then the reverse leg to the goal";
}

// A one-step stroke whose next pose is the goal: the stroke is kept, then the handoff at its
// end keeps the 1-pose goal tail as today (retain_cusp_pose).
TEST(PathHandlerOneStepStrokeTests, OneStepStrokeBeforeGoalPose)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_goal_node", 1);
  auto path = makeOneStepTurningStrokePath();
  path.poses.resize(7);  // ..., C, R, G
  s.handler->setPath(path);
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
  s.handler->transformPath(makeYawPose(0.60 - kStep, 0.5017, kBin, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
  ASSERT_EQ(s.handler->getGlobalPlan().poses.size(), 2u) << "[R, G]";
  EXPECT_NEAR(
    s.handler->getGlobalPlan().poses.back().pose.position.x, path.poses[6].pose.position.x, 1e-6);
}

namespace
{
// Along-track distance from the robot to the stroke end R, as isWithinInversionTolerances()
// measures it for the reverse stroke of makeOneStepTurningStrokePath(): travel yaw = R's yaw + pi.
double alongToStrokeEnd(double x, double y)
{
  const double travel_yaw = kBin + M_PI;
  return (0.60 - kStep - x) * std::cos(travel_yaw) + (0.5017 - y) * std::sin(travel_yaw);
}
}  // namespace

// Review F1/F2 (#631 v2): walk the robot along the kept stroke C -> R in 3 mm steps. The stroke
// must not be handed off until the robot is within the normal cusp gates of R (along-track
// cusp_along_track_threshold 0.015 m, xy inversion_xy_tolerance 0.05 m), and must be handed off
// at R. Once the robot is nearer R than C the segment collapses to [R]; that collapse alone must
// not let the exhausted gate (exhausted_along_track_threshold 0.03 m) release it mid-stroke.
// Run with the test defaults and with live-like exhausted gates (0.30 m / 0.65 rad).
TEST(PathHandlerOneStepStrokeTests, KeptStrokeWalkedInSmallStepsIsHeldUntilItsEnd)
{
  const std::vector<std::vector<rclcpp::Parameter>> param_sets = {
    {},
    {rclcpp::Parameter("dummy.exhausted_cusp_xy_tolerance", 0.30),
      rclcpp::Parameter("dummy.exhausted_cusp_yaw_tolerance", 0.65)}};
  int run = 0;
  for (const auto & extra : param_sets) {
    LogCapture log;
    auto s = makeStrokeHandler(
      "one_step_walk_node_" + std::to_string(run++), 1, std::nullopt, std::nullopt, extra);
    s.handler->setPath(makeOneStepTurningStrokePath());
    s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
    ASSERT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();

    const double rx = 0.60 - kStep, ry = 0.5017;
    bool handed_off = false;
    for (int k = 1; !handed_off; ++k) {
      const double f = std::min(1.0, (0.003 * k) / kStep);
      const double x = 0.60 + f * (rx - 0.60);
      const double y = 0.50 + f * (ry - 0.50);
      s.handler->transformPath(makeYawPose(x, y, f * kBin, "odom"));
      handed_off = s.handler->getInversionLocale() != 2u;
      if (handed_off) {
        const double along = alongToStrokeEnd(x, y);
        EXPECT_LE(along, 0.015 + 1e-9)
          << "handed off with " << along << " m of the stroke still to drive (moved "
          << f * kStep << " m)\n" << log.dump();
        EXPECT_LE(std::hypot(x - rx, y - ry), 0.05) << log.dump();
        EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
      } else {
        ASSERT_LT(f, 1.0) << "stroke not handed off at its end R\n" << log.dump();
      }
    }
  }
}

// Review F1, second path (#631 v2): the handoff at C happened while the robot was still 2 cm
// short of C (allowed: 2 cm <= exhausted_along_track_threshold on the consumed segment). After
// the KEEP the robot is already nearer R than C, so the immediate rebuild collapses [C, R] to
// [R]. The next cycle, with no motion, must not hand the stroke off (1.9 cm of it is left). A
// robot that stopped within cusp_along_track_threshold of R's station is, by the same gate,
// at R, and moves on.
TEST(PathHandlerOneStepStrokeTests, KeepAfterHandoffShortOfCuspIsNotReleasedWithoutMotion)
{
  {
    LogCapture log;
    auto s = makeStrokeHandler("one_step_short_keep_node", 1);
    s.handler->setPath(makeOneStepTurningStrokePath());
    s.handler->transformPath(makeYawPose(0.58, 0.50, 0.0, "odom"));  // handoff at C, 2 cm short
    ASSERT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
    ASSERT_TRUE(log.contains("[HANDOFF_STROKE_KEEP]")) << log.dump();
    s.handler->transformPath(makeYawPose(0.58, 0.50, 0.0, "odom"));  // no motion
    EXPECT_EQ(s.handler->getInversionLocale(), 2u)
      << "kept stroke handed off without motion\n" << log.dump();
    s.handler->transformPath(makeYawPose(0.58, 0.50, 0.0, "odom"));  // still no motion
    EXPECT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
    s.handler->transformPath(makeYawPose(0.60 - kStep, 0.5017, kBin, "odom"));  // at R
    EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
  }
  {
    LogCapture log;
    auto s = makeStrokeHandler("one_step_at_r_keep_node", 1);
    s.handler->setPath(makeOneStepTurningStrokePath());
    s.handler->transformPath(makeYawPose(0.5755, 0.50, 0.0, "odom"));  // 2.45 cm short of C
    ASSERT_EQ(s.handler->getInversionLocale(), 2u) << log.dump();
    ASSERT_LE(alongToStrokeEnd(0.5755, 0.50), 0.015);
    s.handler->transformPath(makeYawPose(0.5755, 0.50, 0.0, "odom"));
    EXPECT_EQ(s.handler->getInversionLocale(), 0u)
      << "robot already at R's station within the cusp gates\n" << log.dump();
  }
}

// Review F3 (#631 v2): flag on, a handoff into an ordinary multi-step segment is the stock cut
// and logs no stroke line (kills a mutant that drops the "R is a cusp" dot-product gate and
// relies on the inversion_recheck fallback).
TEST(PathHandlerOneStepStrokeTests, FlagOnMultiStepSegmentIsStockCutWithoutStrokeLog)
{
  LogCapture log;
  auto s = makeStrokeHandler("one_step_multi_node", 1);
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  for (int i = 0; i <= 4; ++i) {
    path.poses.push_back(makeYawPose(0.40 + 0.05 * i, 0.50, 0.0));  // idx 4 = cusp C
  }
  for (int i = 1; i <= 5; ++i) {
    path.poses.push_back(makeYawPose(0.60 - i * kStep, 0.50, 0.0));  // 5-step reverse leg
  }
  s.handler->setPath(path);
  ASSERT_EQ(s.handler->getInversionLocale(), 5u);
  s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
  EXPECT_EQ(s.handler->getInversionLocale(), 0u) << log.dump();
  ASSERT_FALSE(s.handler->getGlobalPlan().poses.empty());
  EXPECT_NEAR(s.handler->getGlobalPlan().poses.front().pose.position.x, 0.60 - kStep, 1e-6)
    << "stock cut: the plan starts at the first pose after the cusp";
  EXPECT_FALSE(log.contains("HANDOFF_STROKE")) << log.dump();
}

// Review F4 (#631 v2): R itself is collinear with C (no heading change, no lateral offset), so
// only the pose after it, N, decides. N straight back on C's line with C's heading: dropped as a
// straight stub. N turned one heading bin, or N 5 mm off C's line: kept.
TEST(PathHandlerOneStepStrokeTests, PoseAfterStrokeEndDecidesKeepOrDrop)
{
  struct Case
  {
    const char * name;
    double n_dy;
    double n_yaw;
    bool keep;
  };
  const Case cases[] = {
    {"n_straight", 0.0, 0.0, false},
    {"n_turned", 0.0, kBin, true},
    {"n_offset", 0.005, 0.0, true}};
  for (const auto & c : cases) {
    LogCapture log;
    auto s = makeStrokeHandler(std::string("one_step_n_") + c.name, 1);
    auto path = makeOneStepStraightStubPath();  // idx 4 = C, 5 = R (collinear), 6 = N
    path.poses[6] = makeYawPose(
      path.poses[6].pose.position.x, path.poses[6].pose.position.y + c.n_dy, c.n_yaw);
    s.handler->setPath(path);
    ASSERT_EQ(s.handler->getInversionLocale(), 5u) << c.name;
    s.handler->transformPath(makeYawPose(0.60, 0.50, 0.0, "odom"));
    EXPECT_EQ(s.handler->getInversionLocale(), c.keep ? 2u : 0u) << c.name << "\n" << log.dump();
    EXPECT_EQ(log.contains("[HANDOFF_STROKE_KEEP]"), c.keep) << c.name << "\n" << log.dump();
    EXPECT_EQ(log.contains("[HANDOFF_STROKE_DROP]", "rule=straight_stub"), !c.keep)
      << c.name << "\n" << log.dump();
  }
}
