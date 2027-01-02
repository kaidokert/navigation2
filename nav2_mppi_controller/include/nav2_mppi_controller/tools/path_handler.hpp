// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
// Copyright (c) 2023 Dexory
// Copyright (c) 2023 Open Navigation LLC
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

#ifndef NAV2_MPPI_CONTROLLER__TOOLS__PATH_HANDLER_HPP_
#define NAV2_MPPI_CONTROLLER__TOOLS__PATH_HANDLER_HPP_

#include <limits>
#include <vector>
#include <utility>
#include <string>
#include <memory>

#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "tf2_ros/buffer.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "builtin_interfaces/msg/time.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_util/geometry_utils.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_core/goal_checker.hpp"

#include "nav2_mppi_controller/tools/parameters_handler.hpp"

namespace mppi
{

using PathIterator = std::vector<geometry_msgs::msg::PoseStamped>::iterator;
using PathRange = std::pair<PathIterator, PathIterator>;

/**
 * @brief Geometry of one cusp hand-off check, as isWithinInversionTolerances() computed it.
 * Shared with the fail-fast detector and the [HANDOFF_*] log lines so they read the same gate.
 */
struct HandoffCheck
{
  double distance{std::numeric_limits<double>::infinity()};  // robot -> cusp, m
  double yaw_error{0.0};       // |robot yaw - cusp yaw|, rad
  double along{0.0};           // along-track distance still to go, m (negative = past)
  double cross{0.0};           // |sideways offset| from the cusp's travel line, m
  double active_xy_tol{0.0};   // XY gate that applied this cycle, m
  const char * gate{"normal"};  // which gate: normal / exhausted / micro
};

/**
 * @class mppi::PathHandler
 * @brief Manager of incoming reference paths for transformation and processing
 */

class PathHandler
{
public:
  /**
    * @brief Constructor for mppi::PathHandler
    */
  PathHandler() = default;

  /**
    * @brief Destructor for mppi::PathHandler
    */
  ~PathHandler() = default;

  /**
    * @brief Initialize path handler on bringup
    * @param parent WeakPtr to node
    * @param name Name of plugin
    * @param costmap_ros Costmap2DROS object of environment
    * @param tf TF buffer for transformations
    * @param dynamic_parameter_handler Parameter handler object
    */
  void initialize(
    rclcpp_lifecycle::LifecycleNode::WeakPtr parent, const std::string & name,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS>,
    std::shared_ptr<tf2_ros::Buffer>, ParametersHandler *);

  /**
    * @brief Set new reference path
    * @param Plan Path to use
    */
  void setPath(const nav_msgs::msg::Path & plan);

  /**
   * @brief Update the active goal checker so terminal-stub absorption respects
   * the selected checker's XY tolerance.
   * @param goal_checker Pointer to the active goal checker (may be nullptr)
   */
  void setGoalChecker(nav2_core::GoalChecker * goal_checker);

  /**
    * @brief Get reference path
    * @return Path
    */
  nav_msgs::msg::Path & getPath();

  /**
   * @brief transform global plan to local applying constraints,
   * then prune global plan
   * @param robot_pose Pose of robot
   * @return global plan in local frame
   */
  nav_msgs::msg::Path transformPath(const geometry_msgs::msg::PoseStamped & robot_pose);

  /**
   * @brief Get the global goal pose transformed to the local frame
   * @param stamp Time to get the goal pose at
   * @return Transformed goal pose
   */
  geometry_msgs::msg::PoseStamped getTransformedGoal(const builtin_interfaces::msg::Time & stamp);

protected:
  /**
    * @brief Transform a pose to another frame
    * @param frame Frame to transform to
    * @param in_pose Input pose
    * @param out_pose Output pose
    * @return Bool if successful
    */
  bool transformPose(
    const std::string & frame, const geometry_msgs::msg::PoseStamped & in_pose,
    geometry_msgs::msg::PoseStamped & out_pose) const;

  /**
    * @brief Get largest dimension of costmap (radially)
    * @return Max distance from center of costmap to edge
    */
  double getMaxCostmapDist();

  /**
    * @brief Transform a pose to the global reference frame
    * @param pose Current pose
    * @return output poose in global reference frame
    */
  geometry_msgs::msg::PoseStamped
  transformToGlobalPlanFrame(const geometry_msgs::msg::PoseStamped & pose);

  /**
    * @brief Get global plan within window of the local costmap size
    * @param global_pose Robot pose
    * @return plan transformed in the costmap frame and iterator to the first pose of the global
    * plan (for pruning)
    */
  std::pair<nav_msgs::msg::Path, PathIterator> getGlobalPlanConsideringBoundsInCostmapFrame(
    const geometry_msgs::msg::PoseStamped & global_pose);

  /**
    * @brief Prune a path to only interesting portions
    * @param plan Plan to prune
    * @param end Final path iterator
    */
  void prunePlan(nav_msgs::msg::Path & plan, const PathIterator end);

  /**
    * @brief Check if the robot pose is within the set inversion tolerances
    * @param robot_pose Robot's current pose to check
    * @return bool If the robot pose is within the set inversion tolerances
    */
  bool isWithinInversionTolerances(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    bool * handoff_blocked_by_along_track = nullptr,
    double * along_track_remaining = nullptr,
    HandoffCheck * check = nullptr) const;

  /**
    * @brief Fail-fast (default off): throw nav2_core::InvalidPath when the robot has consumed the
    * pre-cusp segment, is outside the active XY gate, and has stopped closing on the cusp.
    * Called once per control cycle from transformPath() after a hand-off check that did not pass.
    */
  void checkHandoffFailFast(
    const geometry_msgs::msg::PoseStamped & global_pose, const HandoffCheck & check,
    bool consumed);

  /** @brief Clear the fail-fast miss state (timer, best and first distance). */
  void resetFailFastState();

  /** @brief Remember the segment's entry pose for the [HANDOFF_*] log lines. */
  void setSegmentEntry(const geometry_msgs::msg::PoseStamped & global_pose);

  /** @brief Log every cusp of the current global plan ([CUSP_PLAN]). */
  void logCuspPlan() const;

  /**
    * @brief XY tolerance for a side use of the hand-off gate: the side-use parameter when set
    * (>= 0), otherwise inversion_xy_tolerance (today's behaviour).
    */
  double sideUseXyTolerance(double side_use_tolerance) const;


  /**
   * @brief Check whether ghost extension should be activated for the current path segment
   * @param transformed_plan Real transformed segment before any synthetic extension
   * @param global_pose Robot pose in plan frame
   * @param tgp_length Current transformed plan arc length
   * @param cusp_dist Output distance from robot to active cusp pose
   * @param heading Output filtered heading estimate for synthetic continuation
   * @return true if ghost extension should be activated
   */
  bool shouldUseGhostPath(
    const nav_msgs::msg::Path & transformed_plan,
    const geometry_msgs::msg::PoseStamped & global_pose,
    const double tgp_length,
    double & cusp_dist,
    double & heading) const;

  /**
   * @brief Estimate a stable continuation heading from the tail of the active path segment
   * @param transformed_plan Real transformed segment before any synthetic extension
   * @param heading Output filtered heading estimate
   * @param heading_variance Output weighted variance around the filtered heading
   * @param seed_arc_length Output total seed arc length used for the estimate
   * @return true if the heading estimate is stable enough to use
   */
  bool estimateGhostHeading(
    const nav_msgs::msg::Path & transformed_plan,
    double & heading,
    double & heading_variance,
    double & seed_arc_length) const;

  /**
   * @brief Append synthetic ghost points continuing the current active segment
   * @param transformed_plan Plan to extend in the costmap frame
   * @param heading Filtered heading estimate for continuation
   * @param target_total_length Desired total transformed path length after extension
   * @param total_length In/out: updated with new total arc length after extension
   * @return number of appended ghost points
   */
  size_t appendGhostPath(
    nav_msgs::msg::Path & transformed_plan,
    const double heading,
    const double target_total_length,
    double & total_length) const;

  /**
   * @brief Check if a costmap-frame pose is traversable for synthetic continuation
   * @param pose Pose in costmap frame
   * @return true if pose is in bounds and not in lethal or inscribed cost
   */
  bool isTraversableCostmapPose(const geometry_msgs::msg::PoseStamped & pose) const;

  /**
   * @brief Compute distance from robot to the active cusp pose
   * @param global_pose Robot pose in plan frame
   * @return cusp distance in meters, or infinity if no active cusp exists
   */
  double getCuspDistance(const geometry_msgs::msg::PoseStamped & global_pose) const;

  /**
   * @brief Travel heading of the segment AFTER the active cusp, in plan frame.
   * Only valid while the handoff has been blocked long enough for the escape
   * policy (Layer 2, notes/cusp_handoff_fix_plan.md) to engage.
   * @param heading Output: atan2 of the first post-cusp displacement
   * @return true when escape is engaged and a post-cusp segment exists
   */
  bool computeEscapeHeading(double & heading) const;

  /**
   * @brief Absorb a terminal direction-flipped goal-snap micro-stub when the
   * final cusp is already within inversion tolerances of the goal pose.
   */
  void absorbTerminalGoalSnapMicroStub();

  /**
   * @brief At a handoff, decide where to cut global_plan_ when the segment after the active
   * cusp is a one-step stroke (ros_dabbling_priv#631).
   *
   * A one-step stroke is global_plan_[inversion_locale_] being itself a cusp: the plan reverses
   * at the active cusp C = [inversion_locale_ - 1], takes ONE step to R = [inversion_locale_]
   * and reverses again at R. Cutting at inversion_locale_ (the stock prune) keeps R only as the
   * first pose of the next segment, so no inversion is left and the stroke vanishes.
   *
   * With keep_one_step_strokes the cut moves back to C so the stroke [C, R] becomes the active
   * segment, unless it is a straight back-and-forth stub (R and the pose after it within the
   * straight-stub yaw AND lateral tolerances of C's pose), which is dropped. Every one-step
   * stroke gets one [HANDOFF_STROKE_KEEP] or [HANDOFF_STROKE_DROP] line naming the rule.
   *
   * Right after the keep the robot stands near C, inside R's xy gate. A kept stroke is held
   * (kept_stroke_active_) until the robot is within cusp_along_track_threshold of R
   * along-track, also after the per-cycle prune has collapsed [C, R] to [R]; only then may the
   * normal or exhausted gate hand it off. The stranded handoff still releases it. A robot that
   * already stands within that threshold of R's station counts as having reached R.
   *
   * @return true to keep the stroke (cut at inversion_locale_ - 1), false to cut as before.
   */
  bool keepOneStepStrokeAtHandoff() const;

  /**
   * @brief Update current_segment_is_reverse_ from the active segment's poses
   * before pruning reduces it to a single pose.
   */
  void updateCurrentSegmentDirection();

  std::string name_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  ParametersHandler * parameters_handler_;

  nav_msgs::msg::Path global_plan_;
  nav_msgs::msg::Path global_plan_up_to_inversion_;
  rclcpp::Logger logger_{rclcpp::get_logger("MPPIController")};
  rclcpp::Clock::SharedPtr clock_;

  double max_robot_pose_search_dist_{0};
  double prune_distance_{0};
  double transform_tolerance_{0};
  float inversion_xy_tolerance_{0.2};
  float inversion_yaw_tolerance_{0.4};
  double min_inversion_horizon_{0.15};
  double ghost_max_extension_{0.35};
  double ghost_point_spacing_{0.05};
  int ghost_min_seed_points_{4};
  double micro_cusp_length_threshold_{0.25};
  double micro_cusp_yaw_scale_{2.0};
  double terminal_stub_max_length_{0.08};
  double terminal_stub_max_yaw_diff_{0.175};
  double goal_checker_xy_tolerance_{0.25};
  double active_goal_checker_xy_tolerance_{0.0};
  double active_goal_checker_yaw_tolerance_{0.0};
  bool has_active_goal_checker_xy_tolerance_{false};
  bool has_active_goal_checker_yaw_tolerance_{false};
  geometry_msgs::msg::Quaternion cusp_original_orientation_{};
  bool has_cusp_original_orientation_{false};
  // Cusp handoff deadlock escape (Layers 1+2, notes/cusp_handoff_fix_plan.md).
  // Cycle-based (one isWithinInversionTolerances call per control cycle) so the
  // policy is deterministic and unit-testable without a clock.
  double handoff_yaw_relax_per_cycle_{0.005};   // rad of extra yaw tol per blocked cycle
  double handoff_yaw_relax_cap_{0.8};           // ceiling for the relaxed yaw tolerance
  double exhausted_cusp_xy_tolerance_{0.0};     // m — xy gate when segment consumed (<=0 off)
  double exhausted_cusp_yaw_tolerance_{0.65};   // rad — yaw gate when segment consumed
  double cusp_along_track_threshold_{0.015};    // m — min remaining along-track before handoff
  double exhausted_along_track_threshold_{0.03};  // m — along-track hold on exhausted segment
  int exhausted_along_track_hold_cycles_{15};   // cycles to hold exhausted along-track gate
  double terminal_yaw_runway_max_tgp_length_{0.15};   // m — max remaining real TGP for runway
  double terminal_yaw_runway_max_goal_dist_{0.16};    // m — max goal dist for yaw runway
  double terminal_yaw_runway_min_yaw_error_{0.18};    // rad — min yaw err to extend runway
  static constexpr double kTerminalRunwayGoalYawToleranceScale = 0.72;
  int handoff_escape_after_cycles_{0};          // blocked cycles before escape ghost engages;
  // <=0 DISABLES escape (default: off until the oscillation latch is implemented;
  // review 2026-09-25).
  // mutable: the check is const to callers, but consecutive-blocked tracking is
  // internal state. Same single-threaded controller model as the members below.
  mutable unsigned int handoff_blocked_cycles_{0u};
  mutable unsigned int exhausted_along_track_cycles_{0u};
  mutable bool has_last_exhausted_check_pose_{false};
  mutable double last_exhausted_check_x_{0.0};
  mutable double last_exhausted_check_y_{0.0};
  mutable double last_exhausted_check_yaw_{0.0};
  // Stranded handoff (#102): the segment before the cusp is fully consumed (no real path left)
  // while the robot is still within this radius of the cusp but outside inversion_xy_tolerance.
  // After stranded_handoff_cycles consecutive cycles, hand off anyway. <= 0 disables.
  double stranded_handoff_radius_{0.0};
  int stranded_handoff_cycles_{20};
  unsigned int stranded_cycles_{0u};
  // Hand-off fail-fast (scratch/cusp_fail_fast/PLAN.md). All GENERIC. Default off; when on, the
  // values must be set explicitly in config. The C++ defaults only make the off state compile.
  bool handoff_fail_fast_enabled_{false};
  double handoff_fail_fast_window_s_{0.5};      // s without a qualifying improvement -> fire
  double handoff_fail_fast_min_closing_{0.005};  // m an improvement must beat the best distance by
  double handoff_fail_fast_max_s_{2.0};          // s hard cap on one eligible miss
  bool ff_active_{false};
  rclcpp::Time ff_start_{0, 0, RCL_ROS_TIME};
  rclcpp::Time ff_last_improvement_{0, 0, RCL_ROS_TIME};
  rclcpp::Time ff_last_tick_{0, 0, RCL_ROS_TIME};  // last eligible-miss tick
  double ff_first_distance_{0.0};
  double ff_best_distance_{0.0};
  bool ff_rebase_{false};  // a replan kept the cusp: rebase the closing baseline next tick
  // Per-segment bookkeeping for the [HANDOFF_OK] / [HANDOFF_FAIL_FAST] lines.
  bool need_segment_entry_{true};
  bool has_segment_entry_{false};
  double segment_entry_x_{0.0};
  double segment_entry_y_{0.0};
  double segment_entry_yaw_{0.0};
  unsigned int cusp_index_{1u};  // 1-based index of the active cusp within the received plan
  bool has_in_gate_since_{false};
  rclcpp::Time in_gate_since_{0, 0, RCL_ROS_TIME};
  // Side uses of the hand-off gate (ROBOT). < 0 = follow inversion_xy_tolerance (today's
  // behaviour), so the gate can be tightened without silently moving these three.
  double progress_anchor_xy_tolerance_{-1.0};  // straight-approach progress anchor radius
  double terminal_stub_xy_tolerance_{-1.0};    // terminal goal-snap stub goal-distance cap
  double micro_cusp_xy_tolerance_{-1.0};       // segment length that counts as a micro-cusp
  // One-step strokes at a handoff (ros_dabbling_priv#631). All GENERIC. Default off: the stock
  // prune drops a stroke of a single plan step (now with a [HANDOFF_STROKE_DROP] log line).
  bool keep_one_step_strokes_{false};
  // Straight back-and-forth stub: a kept-candidate stroke whose end R and the pose after it both
  // lie within these of the cusp's heading (rad) and heading line (m) is dropped, not driven.
  // Numerical-straightness tolerances, far below one Smac heading bin; < 0 disables the drop.
  double one_step_stroke_straight_yaw_tolerance_{0.01};
  double one_step_stroke_straight_lateral_tolerance_{0.002};
  bool enforce_path_inversion_{false};
  unsigned int inversion_locale_{0u};
  bool terminal_stub_aligned_{false};
  bool two_pose_post_cusp_segment_{false};
  // The active segment is a kept one-step stroke [C, R] (#631). Its handoff at R needs the
  // robot within cusp_along_track_threshold of R along-track, even after the per-cycle prune
  // has collapsed the stroke to [R]: the collapse alone must not open the exhausted gate.
  bool kept_stroke_active_{false};
  bool current_segment_is_reverse_{false};
  // Structural length of the active segment, set at handoff time.
  // Thread safety: follows the same single-threaded controller model as
  // global_plan_, global_plan_up_to_inversion_, and inversion_locale_ —
  // all mutated in transformPath() and setPlan() which are called from
  // computeVelocityCommands() on the controller server's single thread.
  double current_segment_length_{std::numeric_limits<double>::infinity()};
};
}  // namespace mppi

#endif  // NAV2_MPPI_CONTROLLER__TOOLS__PATH_HANDLER_HPP_
