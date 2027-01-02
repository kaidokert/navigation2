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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "nav2_mppi_controller/tools/path_handler.hpp"
#include "nav2_mppi_controller/tools/utils.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"

namespace mppi
{

void PathHandler::initialize(
  rclcpp_lifecycle::LifecycleNode::WeakPtr parent, const std::string & name,
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap,
  std::shared_ptr<tf2_ros::Buffer> buffer, ParametersHandler * param_handler)
{
  name_ = name;
  costmap_ = costmap;
  tf_buffer_ = buffer;
  auto node = parent.lock();
  if (!node) {
    throw std::runtime_error("PathHandler: parent node expired during initialize()");
  }
  logger_ = node->get_logger();
  clock_ = node->get_clock();
  parameters_handler_ = param_handler;

  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(max_robot_pose_search_dist_, "max_robot_pose_search_dist", getMaxCostmapDist());
  getParam(prune_distance_, "prune_distance", 1.5);
  getParam(transform_tolerance_, "transform_tolerance", 0.1);
  getParam(enforce_path_inversion_, "enforce_path_inversion", false);
  if (enforce_path_inversion_) {
    getParam(inversion_xy_tolerance_, "inversion_xy_tolerance", 0.2);
    getParam(inversion_yaw_tolerance_, "inversion_yaw_tolerance", 0.4);
    getParam(min_inversion_horizon_, "min_inversion_horizon", 0.15);
    getParam(ghost_max_extension_, "ghost_max_extension", 0.35);
    getParam(ghost_point_spacing_, "ghost_point_spacing", 0.05);
    getParam(ghost_min_seed_points_, "ghost_min_seed_points", 4);
    getParam(micro_cusp_length_threshold_, "micro_cusp_length_threshold", 0.25);
    getParam(micro_cusp_yaw_scale_, "micro_cusp_yaw_scale", 2.0);
    getParam(terminal_stub_max_length_, "terminal_stub_max_length", 0.08);
    getParam(terminal_stub_max_yaw_diff_, "terminal_stub_max_yaw_diff", 0.175);
    getParam(goal_checker_xy_tolerance_, "terminal_stub_goal_xy_tolerance", 0.25);
    getParam(handoff_yaw_relax_per_cycle_, "handoff_yaw_relax_per_cycle", 0.005);
    getParam(handoff_yaw_relax_cap_, "handoff_yaw_relax_cap", 0.8);
    getParam(exhausted_cusp_xy_tolerance_, "exhausted_cusp_xy_tolerance", 0.0);
    getParam(exhausted_cusp_yaw_tolerance_, "exhausted_cusp_yaw_tolerance", 0.65);
    getParam(cusp_along_track_threshold_, "cusp_along_track_threshold", 0.015);
    getParam(exhausted_along_track_threshold_, "exhausted_along_track_threshold", 0.03);
    getParam(exhausted_along_track_hold_cycles_, "exhausted_along_track_hold_cycles", 15);
    getParam(
      terminal_yaw_runway_max_tgp_length_, "terminal_yaw_runway_max_tgp_length", 0.15);
    getParam(
      terminal_yaw_runway_max_goal_dist_, "terminal_yaw_runway_max_goal_dist", 0.16);
    getParam(
      terminal_yaw_runway_min_yaw_error_, "terminal_yaw_runway_min_yaw_error", 0.18);
    // <=0 disables the escape policy (default: disabled pending oscillation latch)
    getParam(handoff_escape_after_cycles_, "handoff_escape_after_cycles", 0);
    getParam(stranded_handoff_radius_, "stranded_handoff_radius", 0.0);
    getParam(stranded_handoff_cycles_, "stranded_handoff_cycles", 20);
    stranded_handoff_cycles_ = std::max(stranded_handoff_cycles_, 1);
    // Hand-off fail-fast (GENERIC, default off). When enabled, set all three values in config.
    getParam(handoff_fail_fast_enabled_, "handoff_fail_fast_enabled", false);
    getParam(handoff_fail_fast_window_s_, "handoff_fail_fast_window_s", 0.5);
    getParam(handoff_fail_fast_min_closing_, "handoff_fail_fast_min_closing", 0.005);
    getParam(handoff_fail_fast_max_s_, "handoff_fail_fast_max_s", 2.0);
    // Side uses of the hand-off gate (ROBOT). -1 = follow inversion_xy_tolerance (unchanged).
    getParam(progress_anchor_xy_tolerance_, "progress_anchor_xy_tolerance", -1.0);
    getParam(terminal_stub_xy_tolerance_, "terminal_stub_xy_tolerance", -1.0);
    getParam(micro_cusp_xy_tolerance_, "micro_cusp_xy_tolerance", -1.0);
    // One-step strokes at a handoff (GENERIC, default off; ros_dabbling_priv#631).
    getParam(keep_one_step_strokes_, "keep_one_step_strokes", false);
    getParam(
      one_step_stroke_straight_yaw_tolerance_, "one_step_stroke_straight_yaw_tolerance", 0.01);
    getParam(
      one_step_stroke_straight_lateral_tolerance_, "one_step_stroke_straight_lateral_tolerance",
      0.002);
    handoff_yaw_relax_per_cycle_ = std::max(handoff_yaw_relax_per_cycle_, 0.0);
    handoff_yaw_relax_cap_ = std::max(
      handoff_yaw_relax_cap_, static_cast<double>(inversion_yaw_tolerance_));
    exhausted_cusp_xy_tolerance_ = std::max(exhausted_cusp_xy_tolerance_, 0.0);
    exhausted_cusp_yaw_tolerance_ = std::max(exhausted_cusp_yaw_tolerance_, 0.0);
    cusp_along_track_threshold_ = std::max(cusp_along_track_threshold_, 0.0);
    exhausted_along_track_threshold_ = std::max(exhausted_along_track_threshold_, 0.0);
    exhausted_along_track_hold_cycles_ = std::max(exhausted_along_track_hold_cycles_, 0);
    terminal_yaw_runway_max_tgp_length_ = std::max(terminal_yaw_runway_max_tgp_length_, 0.0);
    terminal_yaw_runway_max_goal_dist_ = std::max(terminal_yaw_runway_max_goal_dist_, 0.0);
    terminal_yaw_runway_min_yaw_error_ = std::max(terminal_yaw_runway_min_yaw_error_, 0.0);
    if (min_inversion_horizon_ < 0.0) {
      RCLCPP_WARN(logger_,
        "min_inversion_horizon (%.3f) is negative, disabling ghost extension",
        min_inversion_horizon_);
      min_inversion_horizon_ = 0.0;
    }
    ghost_max_extension_ = std::max(ghost_max_extension_, 0.0);
    ghost_point_spacing_ = std::max(
      ghost_point_spacing_,
      costmap_->getCostmap()->getResolution());
    ghost_min_seed_points_ = std::max(ghost_min_seed_points_, 2);
    micro_cusp_length_threshold_ = std::max(micro_cusp_length_threshold_, 0.0);
    micro_cusp_yaw_scale_ = std::max(micro_cusp_yaw_scale_, 1.0);
    terminal_stub_max_length_ = std::max(terminal_stub_max_length_, 0.0);
    terminal_stub_max_yaw_diff_ = std::max(terminal_stub_max_yaw_diff_, 0.0);
    goal_checker_xy_tolerance_ = std::max(goal_checker_xy_tolerance_, 0.0);
    inversion_locale_ = 0u;
  }
}

std::pair<nav_msgs::msg::Path, PathIterator>
PathHandler::getGlobalPlanConsideringBoundsInCostmapFrame(
  const geometry_msgs::msg::PoseStamped & global_pose)
{
  using nav2_util::geometry_utils::euclidean_distance;

  auto begin = global_plan_up_to_inversion_.poses.begin();

  // Limit the search for the closest pose up to max_robot_pose_search_dist on the path
  auto closest_pose_upper_bound =
    nav2_util::geometry_utils::first_after_integrated_distance(
    global_plan_up_to_inversion_.poses.begin(), global_plan_up_to_inversion_.poses.end(),
    max_robot_pose_search_dist_);

  // Find closest point to the robot
  auto closest_point = nav2_util::geometry_utils::min_by(
    begin, closest_pose_upper_bound,
    [&global_pose](const geometry_msgs::msg::PoseStamped & ps) {
      return euclidean_distance(global_pose, ps);
    });

  // When a post-cusp handoff has only 2 poses ([cusp_pose, goal_pose]), or on
  // the terminal segment when path inversion is enforced, retain the penultimate
  // pose when it is within prune_distance_ and inside the costmap bounds so the
  // terminal segment never collapses to a 1-pose (REAL=0.0000m) path.
  if ((two_pose_post_cusp_segment_ ||
    (enforce_path_inversion_ && inversion_locale_ == 0u)) &&
    global_plan_up_to_inversion_.poses.size() >= 2 &&
    closest_point == global_plan_up_to_inversion_.poses.end() - 1)
  {
    auto prev_point = global_plan_up_to_inversion_.poses.end() - 2;
    geometry_msgs::msg::PoseStamped prev_pose = *prev_point;
    prev_pose.header.stamp = global_pose.header.stamp;
    prev_pose.header.frame_id = global_plan_.header.frame_id;
    geometry_msgs::msg::PoseStamped prev_costmap_pose;
    unsigned int prev_mx, prev_my;
    if (euclidean_distance(prev_pose, *closest_point) <= prune_distance_ &&
      transformPose(costmap_->getGlobalFrameID(), prev_pose, prev_costmap_pose) &&
      costmap_->getCostmap()->worldToMap(
        prev_costmap_pose.pose.position.x, prev_costmap_pose.pose.position.y, prev_mx, prev_my))
    {
      closest_point = prev_point;
    }
  }

  nav_msgs::msg::Path transformed_plan;
  transformed_plan.header.frame_id = costmap_->getGlobalFrameID();
  transformed_plan.header.stamp = global_pose.header.stamp;

  auto pruned_plan_end =
    nav2_util::geometry_utils::first_after_integrated_distance(
    closest_point, global_plan_up_to_inversion_.poses.end(), prune_distance_);

  unsigned int mx, my;
  // Find the furthest relevent pose on the path to consider within costmap
  // bounds
  // Transforming it to the costmap frame in the same loop
  for (auto global_plan_pose = closest_point; global_plan_pose != pruned_plan_end;
    ++global_plan_pose)
  {
    // Transform from global plan frame to costmap frame
    geometry_msgs::msg::PoseStamped costmap_plan_pose;
    global_plan_pose->header.stamp = global_pose.header.stamp;
    global_plan_pose->header.frame_id = global_plan_.header.frame_id;
    transformPose(costmap_->getGlobalFrameID(), *global_plan_pose, costmap_plan_pose);

    // Check if pose is inside the costmap
    if (!costmap_->getCostmap()->worldToMap(
        costmap_plan_pose.pose.position.x, costmap_plan_pose.pose.position.y, mx, my))
    {
      return {transformed_plan, closest_point};
    }

    // Filling the transformed plan to return with the transformed pose
    transformed_plan.poses.push_back(costmap_plan_pose);
  }

  return {transformed_plan, closest_point};
}

geometry_msgs::msg::PoseStamped PathHandler::transformToGlobalPlanFrame(
  const geometry_msgs::msg::PoseStamped & pose)
{
  if (global_plan_up_to_inversion_.poses.empty()) {
    throw nav2_core::InvalidPath("Received plan with zero length");
  }

  geometry_msgs::msg::PoseStamped robot_pose;
  if (!transformPose(global_plan_up_to_inversion_.header.frame_id, pose, robot_pose)) {
    throw nav2_core::ControllerTFError(
            "Unable to transform robot pose into global plan's frame");
  }

  return robot_pose;
}

nav_msgs::msg::Path PathHandler::transformPath(
  const geometry_msgs::msg::PoseStamped & robot_pose)
{
  // Find relevent bounds of path to use
  geometry_msgs::msg::PoseStamped global_pose;
  try {
    global_pose = transformToGlobalPlanFrame(robot_pose);
  } catch (...) {
    stranded_cycles_ = 0u;  // a failed cycle breaks the consecutive stranded count
    resetFailFastState();   // likewise for the fail-fast miss timer
    has_in_gate_since_ = false;  // and the in-gate time: a TF outage is not time in the gate
    throw;
  }
  if (need_segment_entry_) {
    // setPath() has no robot pose: the first segment's entry pose is the first one seen here.
    setSegmentEntry(global_pose);
  }
  auto [transformed_plan, lower_bound] = getGlobalPlanConsideringBoundsInCostmapFrame(global_pose);

  prunePlan(global_plan_up_to_inversion_, lower_bound);

  bool handoff_blocked_by_along_track = false;
  double along_track_remaining = 0.0;
  if (enforce_path_inversion_ && inversion_locale_ != 0u && !terminal_stub_aligned_) {
    // Stranded handoff (#102): with the segment fully consumed and the robot beside the cusp but
    // outside the xy gate, the tolerance check can never pass and MPPI rocks on a ghost stub.
    // The cycle threshold is clamped here as well: dynamic parameter updates bypass initialize().
    bool stranded_handoff = false;
    if (stranded_handoff_radius_ > 0.0) {
      const double cusp_d = getCuspDistance(global_pose);
      // Measure the pruned segment itself, not transformed_plan: prune_distance or the costmap
      // bounds can clip the local plan to one pose while part of the approach remains.
      const bool consumed = utils::pathLength(global_plan_up_to_inversion_) < 1e-3;
      if (consumed && cusp_d > inversion_xy_tolerance_ && cusp_d <= stranded_handoff_radius_) {
        const int cycles = std::max(stranded_handoff_cycles_, 1);
        const unsigned int needed = static_cast<unsigned int>(cycles);
        if (++stranded_cycles_ >= needed) {
          stranded_handoff = true;
          RCLCPP_INFO(logger_,
            "[HANDOFF_STRANDED] cusp=%.3fm (gate %.2f, radius %.2f) after %u cycles",
            cusp_d, inversion_xy_tolerance_, stranded_handoff_radius_, stranded_cycles_);
        }
      } else {
        stranded_cycles_ = 0u;
      }
    } else {
      stranded_cycles_ = 0u;
    }
    HandoffCheck check;
    const bool handed_off = stranded_handoff || isWithinInversionTolerances(
      global_pose, &handoff_blocked_by_along_track, &along_track_remaining, &check);
    if (!handed_off) {
      // Time the robot has spent inside the active XY gate without handing off (log field).
      if (check.distance <= check.active_xy_tol) {
        if (!has_in_gate_since_ && clock_) {
          in_gate_since_ = clock_->now();
          has_in_gate_since_ = true;
        }
      } else {
        has_in_gate_since_ = false;
      }
      if (handoff_fail_fast_enabled_) {
        // Same consumed test as the stranded handoff. Inside an enabled stranded radius the
        // stranded handoff owns the miss, so fail-fast only acts beyond it.
        const bool consumed = utils::pathLength(global_plan_up_to_inversion_) < 1e-3;
        const bool stranded_zone =
          stranded_handoff_radius_ > 0.0 &&
          getCuspDistance(global_pose) <= stranded_handoff_radius_;  // same double as the
                                                                     // stranded test above
        checkHandoffFailFast(global_pose, check, consumed && !stranded_zone);
      } else {
        resetFailFastState();
      }
    }
    if (handed_off) {
      {
        const auto & cusp_pose = global_plan_up_to_inversion_.poses.back().pose.position;
        const double blocked_s = (has_in_gate_since_ && clock_) ?
          (clock_->now() - in_gate_since_).seconds() : -1.0;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double xy = stranded_handoff ? getCuspDistance(global_pose) : check.distance;
        RCLCPP_INFO(logger_,
          "[HANDOFF_OK] cusp=%u gate=%s xy=%.4fm along=%.4fm cross=%.4fm yaw=%.3frad "
          "gate_xy=%.3fm blocked_s=%.2f seg_len=%.3fm robot=(%.3f,%.3f,%.3f) "
          "cusp_pose=(%.3f,%.3f) entry=(%.3f,%.3f,%.3f)",
          cusp_index_, stranded_handoff ? "stranded" : check.gate, xy,
          stranded_handoff ? nan : check.along, stranded_handoff ? nan : check.cross,
          stranded_handoff ? nan : check.yaw_error,
          stranded_handoff ? stranded_handoff_radius_ : check.active_xy_tol, blocked_s,
          current_segment_length_,
          global_pose.pose.position.x, global_pose.pose.position.y,
          tf2::getYaw(global_pose.pose.orientation), cusp_pose.x, cusp_pose.y,
          has_segment_entry_ ? segment_entry_x_ : nan,
          has_segment_entry_ ? segment_entry_y_ : nan,
          has_segment_entry_ ? segment_entry_yaw_ : nan);
      }
      ++cusp_index_;
      setSegmentEntry(global_pose);
      has_in_gate_since_ = false;
      resetFailFastState();
      stranded_cycles_ = 0u;
      // A stranded handoff short-circuits the tolerance check, which would otherwise have reset the
      // Layer 1 count; do it here so no relaxation carries into the next segment.
      handoff_blocked_cycles_ = 0u;
      const size_t post_cusp_poses =
        global_plan_.poses.size() > static_cast<size_t>(inversion_locale_) ?
        global_plan_.poses.size() - static_cast<size_t>(inversion_locale_) : 0u;
      const bool retain_cusp_pose = (post_cusp_poses == 1u && inversion_locale_ >= 1u);
      // A one-step stroke after the cusp keeps the cusp pose as its first pose, as the 1-pose
      // tail above does, so the stroke survives as [cusp, stroke end] (#631).
      const bool keep_stroke = !retain_cusp_pose && keepOneStepStrokeAtHandoff();
      const size_t prune_idx = (retain_cusp_pose || keep_stroke) ?
        static_cast<size_t>(inversion_locale_ - 1u) :
        static_cast<size_t>(inversion_locale_);
      prunePlan(global_plan_, global_plan_.poses.begin() + prune_idx);
      global_plan_up_to_inversion_ = global_plan_;
      inversion_locale_ = utils::removePosesAfterFirstInversion(global_plan_up_to_inversion_);
      // The kept segment must be exactly [cusp, stroke end]. keepOneStepStrokeAtHandoff()
      // repeats findFirstPathInversion's float test; should the two ever disagree (e.g. a
      // near-perpendicular step under -ffast-math contraction), fall back to the stock cut
      // rather than run a segment past the stroke end.
      constexpr unsigned int kKeptStrokeLocale = 2u;  // [cusp, stroke end]
      if (keep_stroke && inversion_locale_ != kKeptStrokeLocale) {
        RCLCPP_WARN(logger_,
          "[HANDOFF_STROKE_DROP] cusps=%u->%u rescan found inv=%u, not the stroke end: "
          "rule=inversion_recheck (stock cut)", cusp_index_ - 1u, cusp_index_, inversion_locale_);
        prunePlan(global_plan_, global_plan_.poses.begin() + 1);
        global_plan_up_to_inversion_ = global_plan_;
        inversion_locale_ = utils::removePosesAfterFirstInversion(global_plan_up_to_inversion_);
      }
      kept_stroke_active_ = keep_stroke && inversion_locale_ == kKeptStrokeLocale;
      has_cusp_original_orientation_ = false;
      if (inversion_locale_ > 0u &&
        static_cast<size_t>(inversion_locale_) <= global_plan_.poses.size())
      {
        cusp_original_orientation_ =
          global_plan_.poses[inversion_locale_ - 1u].pose.orientation;
        has_cusp_original_orientation_ = true;
      }
      // Not set for a kept stroke: that flag pins the penultimate pose, so a kept [cusp, R]
      // could never collapse to [R] and the exhausted / stranded handoff gates (which need a
      // consumed segment) could never release it. A kept stroke collapses like any segment;
      // kept_stroke_active_ stops that collapse from handing it off before the robot is at R.
      two_pose_post_cusp_segment_ =
        retain_cusp_pose && (global_plan_up_to_inversion_.poses.size() == 2u);
      handoff_blocked_cycles_ = 0u;
      exhausted_along_track_cycles_ = 0u;
      has_last_exhausted_check_pose_ = false;
      current_segment_length_ = static_cast<double>(
        utils::pathLength(global_plan_up_to_inversion_));
      updateCurrentSegmentDirection();
      absorbTerminalGoalSnapMicroStub();
      {
        const auto & cusp_pose = global_plan_up_to_inversion_.poses.back();
        double dx = global_pose.pose.position.x - cusp_pose.pose.position.x;
        double dy = global_pose.pose.position.y - cusp_pose.pose.position.y;
        RCLCPP_INFO(logger_,
          "[HANDOFF_SEG] new segment: pts=%zu len=%.3fm inv=%u "
          "robot=(%.3f,%.3f) next_cusp=(%.3f,%.3f) dist=%.3fm",
          global_plan_up_to_inversion_.poses.size(),
          current_segment_length_, inversion_locale_,
          global_pose.pose.position.x, global_pose.pose.position.y,
          cusp_pose.pose.position.x, cusp_pose.pose.position.y,
          std::hypot(dx, dy));
      }

      // Immediate rebuild: the transformed_plan computed above is stale (from
      // pre-handoff state). Rebuild so ghost extension sees the new segment
      // direction, enabling correct reverse-heading extrapolation.
      auto [refreshed_plan, refreshed_bound] =
        getGlobalPlanConsideringBoundsInCostmapFrame(global_pose);
      transformed_plan = std::move(refreshed_plan);
      prunePlan(global_plan_up_to_inversion_, refreshed_bound);
    }
  } else {
    stranded_cycles_ = 0u;
    resetFailFastState();
  }

  const double real_tgp_length = static_cast<double>(utils::pathLength(transformed_plan));
  double tgp_length = real_tgp_length;
  double cusp_dist = std::numeric_limits<double>::infinity();
  double ghost_heading = 0.0;

  // Layer 2 escape (notes/cusp_handoff_fix_plan.md): the handoff has been
  // blocked long enough that extrapolating the consumed segment cannot help —
  // extend along the NEXT segment's travel direction instead, so the optimizer
  // has a reachable objective that also reduces the blocking yaw error.
  double escape_heading_plan = 0.0;
  bool escape_handled = false;
  if (enforce_path_inversion_ && inversion_locale_ != 0u &&
    computeEscapeHeading(escape_heading_plan) && !transformed_plan.poses.empty())
  {
    // Rotate the plan-frame direction into the costmap frame by transforming
    // the two plan poses that define it (same convention as the bounds loop).
    geometry_msgs::msg::PoseStamped a = global_plan_.poses[inversion_locale_ - 1];
    geometry_msgs::msg::PoseStamped b = global_plan_.poses[inversion_locale_];
    a.header.stamp = global_pose.header.stamp;
    a.header.frame_id = global_plan_.header.frame_id;
    b.header.stamp = global_pose.header.stamp;
    b.header.frame_id = global_plan_.header.frame_id;
    geometry_msgs::msg::PoseStamped ta, tb;
    double escape_heading = escape_heading_plan;
    if (transformPose(costmap_->getGlobalFrameID(), a, ta) &&
      transformPose(costmap_->getGlobalFrameID(), b, tb))
    {
      escape_heading = std::atan2(
        tb.pose.position.y - ta.pose.position.y,
        tb.pose.position.x - ta.pose.position.x);
    }
    const double target_total_length = std::min(
      min_inversion_horizon_,
      real_tgp_length + std::max(ghost_point_spacing_ * 4.0, ghost_max_extension_));
    const size_t before = transformed_plan.poses.size();
    const size_t appended = appendGhostPath(
      transformed_plan, escape_heading, target_total_length, tgp_length);
    if (appended > 0) {
      // Path poses carry NOSE orientation; on a reversing post-cusp segment
      // that is travel+pi. appendGhostPath stamps the travel heading, which
      // would make PathAlignCritic(use_path_orientations) penalize exactly
      // the reverse move the escape encourages — use the post-cusp pose's
      // own orientation instead (review finding 5, 2026-09-25).
      for (size_t i = before; i < transformed_plan.poses.size(); ++i) {
        transformed_plan.poses[i].pose.orientation = tb.pose.orientation;
      }
      escape_handled = true;
      if (clock_) {
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
          "[HANDOFF_ESCAPE] blocked=%u appended=%zu pts along next-segment "
          "heading=%.3frad real=%.4fm total=%.4fm",
          handoff_blocked_cycles_, appended, escape_heading,
          real_tgp_length, tgp_length);
      }
    }
    // appended == 0 (escape direction blocked by cost): fall through to the
    // normal ghost branch below (review finding 8).
  }
  const bool short_unhandled_inversion =
    !escape_handled && real_tgp_length < min_inversion_horizon_ && inversion_locale_ != 0u;
  if (!escape_handled && shouldUseGhostPath(
      transformed_plan, global_pose, real_tgp_length, cusp_dist,
      ghost_heading))
  {
    // Cap ghost extension proportional to remaining segment length.
    // For micro-segments (e.g. 11cm), extending by ghost_max_extension_ (70cm)
    // overwhelms the actual maneuver — MPPI commits to a long trajectory in the
    // wrong direction.  Instead, extend by at most the real TGP length (doubling
    // the visible path) with a floor of ghost_point_spacing_ * 4 so even a fully
    // consumed segment gets a minimal gradient signal.
    const double proportional_ext = std::max(
      ghost_point_spacing_ * 4.0,
      std::min(real_tgp_length, ghost_max_extension_));
    const double target_total_length = std::min(
      min_inversion_horizon_,
      real_tgp_length + proportional_ext);
    const size_t appended = appendGhostPath(
      transformed_plan, ghost_heading, target_total_length, tgp_length);
    if (appended > 0) {
      RCLCPP_INFO(logger_,
        "[GHOST_PATH] appended %zu pts heading=%.3frad(%.0fdeg) "
        "real=%.4fm total=%.4fm cusp=%.4fm",
        appended, ghost_heading, ghost_heading * 180.0 / M_PI,
        real_tgp_length, tgp_length, cusp_dist);
    }
  } else if (short_unhandled_inversion) {
    // Log WHY ghost didn't fire when TGP is short
    cusp_dist = getCuspDistance(global_pose);
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
      "[GHOST_SKIP] tgp=%.4fm pts=%zu inv=%u cusp=%.3fm",
      real_tgp_length, transformed_plan.poses.size(), inversion_locale_, cusp_dist);
  }

  // If the along-track guard blocks handoff after pruning has reduced the local
  // plan to one pose, only add a robot-to-cusp anchor for a short, near-straight
  // setup whose singleton is the actual planner cusp. A singleton caused by a
  // local-costmap boundary may be an ordinary waypoint; do not create a chord
  // across an unseen bend.
  if (handoff_blocked_by_along_track && transformed_plan.poses.size() == 1u) {
    const bool has_active_cusp = inversion_locale_ > 0u &&
      static_cast<size_t>(inversion_locale_) <= global_plan_.poses.size();
    if (has_active_cusp) {
      const size_t cusp_index = static_cast<size_t>(inversion_locale_ - 1u);
      bool singleton_is_cusp = false;
      geometry_msgs::msg::PoseStamped cusp_costmap_pose;
      auto cusp_pose = global_plan_.poses[cusp_index];
      cusp_pose.header.stamp = global_pose.header.stamp;
      cusp_pose.header.frame_id = global_plan_.header.frame_id;
      if (transformPose(costmap_->getGlobalFrameID(), cusp_pose, cusp_costmap_pose)) {
        const auto & singleton = transformed_plan.poses.back().pose.position;
        const auto & cusp = cusp_costmap_pose.pose.position;
        singleton_is_cusp = std::hypot(singleton.x - cusp.x, singleton.y - cusp.y) <= 1e-3;
      }

      const double dx_to_cusp =
        global_plan_.poses[cusp_index].pose.position.x - global_pose.pose.position.x;
      const double dy_to_cusp =
        global_plan_.poses[cusp_index].pose.position.y - global_pose.pose.position.y;
      const double chord_length_sq = dx_to_cusp * dx_to_cusp + dy_to_cusp * dy_to_cusp;
      double max_chord_deviation = 0.0;
      bool short_path_is_straight = chord_length_sq > 1e-8 &&
        current_segment_length_ < micro_cusp_length_threshold_;
      if (short_path_is_straight) {
        size_t segment_start = cusp_index;
        double segment_length = 0.0;
        while (segment_start > 0u &&
          segment_length < current_segment_length_ - 1e-4)
        {
          const auto & current = global_plan_.poses[segment_start].pose.position;
          const auto & previous = global_plan_.poses[segment_start - 1u].pose.position;
          segment_length += std::hypot(current.x - previous.x, current.y - previous.y);
          --segment_start;
        }

        for (size_t i = segment_start; i <= cusp_index; ++i) {
          const auto & point = global_plan_.poses[i].pose.position;
          const double px = point.x - global_pose.pose.position.x;
          const double py = point.y - global_pose.pose.position.y;
          // Use distance to the infinite chord line. Clamping at either chord
          // endpoint would mistake a collinear point behind the robot for a
          // large bend, while skipping extrapolated samples can miss a real
          // off-axis setup point.
          const double projection =
            (px * dx_to_cusp + py * dy_to_cusp) / chord_length_sq;
          const double deviation_x = px - projection * dx_to_cusp;
          const double deviation_y = py - projection * dy_to_cusp;
          max_chord_deviation = std::max(
            max_chord_deviation, std::hypot(deviation_x, deviation_y));
        }
        short_path_is_straight = max_chord_deviation <= cusp_along_track_threshold_;
      }

      const auto & actual_cusp = global_plan_.poses[cusp_index].pose.position;
      const double robot_to_cusp = std::hypot(
        actual_cusp.x - global_pose.pose.position.x,
        actual_cusp.y - global_pose.pose.position.y);
      geometry_msgs::msg::PoseStamped progress_anchor;
      unsigned int anchor_mx, anchor_my;
      if (singleton_is_cusp && short_path_is_straight &&
        robot_to_cusp <= sideUseXyTolerance(progress_anchor_xy_tolerance_) &&
        transformPose(costmap_->getGlobalFrameID(), global_pose, progress_anchor) &&
        costmap_->getCostmap()->worldToMap(
          progress_anchor.pose.position.x, progress_anchor.pose.position.y,
          anchor_mx, anchor_my))
      {
        transformed_plan.poses.insert(transformed_plan.poses.begin(), progress_anchor);
        tgp_length = static_cast<double>(utils::pathLength(transformed_plan));
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
          "[HANDOFF_PROGRESS_TARGET] straight cusp approach anchor added "
          "along=%.3fm target=%.3fm deviation=%.3fm",
          along_track_remaining, tgp_length, max_chord_deviation);
      } else {
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
          "[HANDOFF_PROGRESS_TARGET_SKIP] singleton_cusp=%d straight=%d "
          "robot_cusp=%.3fm deviation=%.3fm",
          singleton_is_cusp, short_path_is_straight, robot_to_cusp, max_chord_deviation);
      }
    } else {
      RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
        "[HANDOFF_PROGRESS_TARGET_SKIP] no active cusp index");
    }
  }

  if (transformed_plan.poses.empty()) {
    throw nav2_core::InvalidPath("Resulting plan has 0 poses in it.");
  }

  cusp_dist = std::isfinite(cusp_dist) ? cusp_dist : getCuspDistance(global_pose);
  RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
    "[PathHandler] TGP_PTS=%zu REAL=%.4fm TOTAL=%.4fm INV=%u CUSP=%.4fm",
    transformed_plan.poses.size(), real_tgp_length, tgp_length,
    inversion_locale_, cusp_dist);

  return transformed_plan;
}

bool PathHandler::shouldUseGhostPath(
  const nav_msgs::msg::Path & transformed_plan,
  const geometry_msgs::msg::PoseStamped & global_pose,
  const double tgp_length,
  double & cusp_dist,
  double & heading) const
{
  if (!enforce_path_inversion_ || min_inversion_horizon_ <= 0.0 ||
    transformed_plan.poses.empty() || tgp_length >= min_inversion_horizon_)
  {
    return false;
  }

  cusp_dist = getCuspDistance(global_pose);

  if (inversion_locale_ == 0u) {
    // Terminal segment yaw-alignment runway: once the robot has reached the
    // final poses (<= terminal_yaw_runway_max_tgp_length_) of the terminal real
    // path inside the XY goal region (cusp_dist <= terminal_yaw_runway_max_goal_dist_)
    // but still has an unaligned heading relative to the final goal pose,
    // extend a short ghost runway along the goal tangent so PathFollowCritic
    // and PathAlignCritic pull the Ackermann chassis into goal yaw tolerance
    // without cutting the approach curve early.
    if (transformed_plan.poses.size() < 2u ||
      global_plan_up_to_inversion_.poses.empty() ||
      tgp_length > terminal_yaw_runway_max_tgp_length_ ||
      cusp_dist > terminal_yaw_runway_max_goal_dist_)
    {
      return false;
    }
    const double plan_goal_yaw =
      tf2::getYaw(global_plan_up_to_inversion_.poses.back().pose.orientation);
    const double robot_yaw = tf2::getYaw(global_pose.pose.orientation);
    const double goal_yaw_err = std::fabs(
      angles::shortest_angular_distance(robot_yaw, plan_goal_yaw));
    const double min_yaw_err = has_active_goal_checker_yaw_tolerance_ ?
      std::min(
        terminal_yaw_runway_min_yaw_error_,
        active_goal_checker_yaw_tolerance_ * kTerminalRunwayGoalYawToleranceScale) :
      terminal_yaw_runway_min_yaw_error_;
    if (goal_yaw_err > min_yaw_err) {
      const double costmap_goal_yaw =
        tf2::getYaw(transformed_plan.poses.back().pose.orientation);
      heading = current_segment_is_reverse_ ?
        angles::normalize_angle(costmap_goal_yaw + M_PI) : costmap_goal_yaw;
      return true;
    }
    return false;
  }

  double heading_variance = 0.0;
  double seed_arc_length = 0.0;
  if (!estimateGhostHeading(transformed_plan, heading, heading_variance, seed_arc_length)) {
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 200,
      "[GHOST_DIAG] heading estimation failed (tgp=%.4fm pts=%zu seed_arc=%.4f)",
      tgp_length, transformed_plan.poses.size(), seed_arc_length);
    return false;
  }

  return true;
}

bool PathHandler::estimateGhostHeading(
  const nav_msgs::msg::Path & transformed_plan,
  double & heading,
  double & heading_variance,
  double & seed_arc_length) const
{
  heading = 0.0;
  heading_variance = std::numeric_limits<double>::infinity();
  seed_arc_length = 0.0;

  // Single-point fallback: use the pose orientation as heading, but detect
  // reverse segments and flip by 180°. The pose orientation is the robot's
  // nose direction; for reverse segments, travel direction is opposite.
  if (transformed_plan.poses.size() == 1) {
    double pose_yaw = tf2::getYaw(transformed_plan.poses[0].pose.orientation);

    bool is_reverse_segment = current_segment_is_reverse_;
    if (!is_reverse_segment && global_plan_up_to_inversion_.poses.size() >= 2) {
      const auto & p0 = global_plan_up_to_inversion_.poses[0].pose.position;
      const auto & p1 = global_plan_up_to_inversion_.poses[1].pose.position;
      double travel_dir = std::atan2(p1.y - p0.y, p1.x - p0.x);
      if (std::fabs(angles::shortest_angular_distance(pose_yaw, travel_dir)) > M_PI_2) {
        is_reverse_segment = true;
      }
    }
    if (is_reverse_segment) {
      pose_yaw = angles::normalize_angle(pose_yaw + M_PI);
      RCLCPP_INFO(logger_,
        "[GHOST_FLIP] Single-point reverse detected: pose=%.0fdeg -> travel=%.0fdeg",
        tf2::getYaw(transformed_plan.poses[0].pose.orientation) * 180.0 / M_PI,
        pose_yaw * 180.0 / M_PI);
    }

    heading = pose_yaw;
    heading_variance = 0.0;
    seed_arc_length = 0.0;  // Single point — no arc, but heading is valid
    return true;
  }

  // Use configured seed count when available, but accept as few as 2 points
  // for post-handoff micro-segments.
  constexpr size_t hard_floor = 2u;
  const size_t seed_points = std::min(
    static_cast<size_t>(ghost_min_seed_points_),
    std::max(hard_floor, transformed_plan.poses.size()));
  if (transformed_plan.poses.size() < hard_floor) {
    return false;
  }

  const size_t start = transformed_plan.poses.size() - seed_points;
  double sum_x = 0.0;
  double sum_y = 0.0;
  double total_weight = 0.0;
  size_t valid_segments = 0u;

  for (size_t i = start + 1; i < transformed_plan.poses.size(); ++i) {
    const auto & prev = transformed_plan.poses[i - 1].pose.position;
    const auto & curr = transformed_plan.poses[i].pose.position;
    const double dx = curr.x - prev.x;
    const double dy = curr.y - prev.y;
    const double seg_len = std::hypot(dx, dy);
    if (seg_len < 1e-4) {
      continue;
    }

    const double seg_heading = std::atan2(dy, dx);
    seed_arc_length += seg_len;
    sum_x += std::cos(seg_heading) * seg_len;
    sum_y += std::sin(seg_heading) * seg_len;
    total_weight += seg_len;
    valid_segments++;
  }

  if (valid_segments == 0u) {
    return false;
  }

  heading = std::atan2(sum_y, sum_x);

  double weighted_variance = 0.0;
  for (size_t i = start + 1; i < transformed_plan.poses.size(); ++i) {
    const auto & prev = transformed_plan.poses[i - 1].pose.position;
    const auto & curr = transformed_plan.poses[i].pose.position;
    const double dx = curr.x - prev.x;
    const double dy = curr.y - prev.y;
    const double seg_len = std::hypot(dx, dy);
    if (seg_len < 1e-4) {
      continue;
    }

    const double seg_heading = std::atan2(dy, dx);
    const double diff = angles::shortest_angular_distance(heading, seg_heading);
    weighted_variance += diff * diff * seg_len;
  }
  heading_variance = weighted_variance / total_weight;

  return true;
}

size_t PathHandler::appendGhostPath(
  nav_msgs::msg::Path & transformed_plan,
  const double heading,
  const double target_total_length,
  double & total_length) const
{
  if (transformed_plan.poses.empty()) {
    return 0u;
  }

  if (target_total_length <= total_length || ghost_point_spacing_ <= 0.0) {
    return 0u;
  }

  const double requested_extension = std::min(
    target_total_length - total_length,
    ghost_max_extension_);
  if (requested_extension <= 1e-4) {
    return 0u;
  }

  size_t appended = 0u;
  double appended_length = 0.0;
  auto next_pose = transformed_plan.poses.back();
  // Preserve the robot nose orientation on reverse segments (where travel heading
  // is nose + pi) and whenever terminal_stub_aligned_ has stamped the final goal
  // orientation onto the cusp pose.
  const double endpoint_yaw = tf2::getYaw(next_pose.pose.orientation);
  if (!terminal_stub_aligned_ && inversion_locale_ != 0u &&
    std::fabs(angles::shortest_angular_distance(endpoint_yaw, heading)) <= M_PI_2)
  {
    next_pose.pose.orientation = nav2_util::geometry_utils::orientationAroundZAxis(heading);
  }

  while (appended_length + 1e-4 < requested_extension) {
    const double step = std::min(
      ghost_point_spacing_,
      requested_extension - appended_length);
    next_pose.pose.position.x += std::cos(heading) * step;
    next_pose.pose.position.y += std::sin(heading) * step;

    if (!isTraversableCostmapPose(next_pose)) {
      break;
    }

    transformed_plan.poses.push_back(next_pose);
    appended++;
    appended_length += step;
  }

  total_length += appended_length;
  return appended;
}

bool PathHandler::isTraversableCostmapPose(const geometry_msgs::msg::PoseStamped & pose) const
{
  unsigned int mx, my;
  auto * costmap = costmap_->getCostmap();
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap->getMutex()));
  if (!costmap->worldToMap(pose.pose.position.x, pose.pose.position.y, mx, my)) {
    return false;
  }

  const unsigned char cost = costmap->getCost(mx, my);
  return cost < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
}

double PathHandler::getCuspDistance(const geometry_msgs::msg::PoseStamped & global_pose) const
{
  if (global_plan_up_to_inversion_.poses.empty()) {
    return std::numeric_limits<double>::infinity();
  }

  const auto & cusp = global_plan_up_to_inversion_.poses.back();
  return std::hypot(
    global_pose.pose.position.x - cusp.pose.position.x,
    global_pose.pose.position.y - cusp.pose.position.y);
}

bool PathHandler::transformPose(
  const std::string & frame, const geometry_msgs::msg::PoseStamped & in_pose,
  geometry_msgs::msg::PoseStamped & out_pose) const
{
  if (in_pose.header.frame_id == frame) {
    out_pose = in_pose;
    return true;
  }

  try {
    tf_buffer_->transform(
      in_pose, out_pose, frame,
      tf2::durationFromSec(transform_tolerance_));
    out_pose.header.frame_id = frame;
    return true;
  } catch (tf2::TransformException & ex) {
    RCLCPP_ERROR(logger_, "Exception in transformPose: %s", ex.what());
  }
  return false;
}

double PathHandler::getMaxCostmapDist()
{
  const auto & costmap = costmap_->getCostmap();
  return static_cast<double>(std::max(costmap->getSizeInCellsX(), costmap->getSizeInCellsY())) *
         costmap->getResolution() * 0.50;
}

void PathHandler::setPath(const nav_msgs::msg::Path & plan)
{
  bool had_prev_cusp = false;
  geometry_msgs::msg::Pose prev_cusp_pose{};
  if (enforce_path_inversion_ && inversion_locale_ > 0u &&
    !global_plan_up_to_inversion_.poses.empty())
  {
    had_prev_cusp = true;
    prev_cusp_pose = global_plan_up_to_inversion_.poses.back().pose;
    if (has_cusp_original_orientation_) {
      prev_cusp_pose.orientation = cusp_original_orientation_;
    }
  }

  global_plan_ = plan;
  stranded_cycles_ = 0u;
  global_plan_up_to_inversion_ = global_plan_;
  terminal_stub_aligned_ = false;
  two_pose_post_cusp_segment_ = false;
  kept_stroke_active_ = false;
  has_cusp_original_orientation_ = false;
  bool same_active_cusp = false;
  bool cusp_moved = false;
  if (enforce_path_inversion_) {
    inversion_locale_ = utils::removePosesAfterFirstInversion(global_plan_up_to_inversion_);
    if (inversion_locale_ > 0u &&
      static_cast<size_t>(inversion_locale_) <= global_plan_.poses.size())
    {
      cusp_original_orientation_ =
        global_plan_.poses[inversion_locale_ - 1u].pose.orientation;
      has_cusp_original_orientation_ = true;
      if (had_prev_cusp && !global_plan_up_to_inversion_.poses.empty()) {
        const auto & new_cusp = global_plan_up_to_inversion_.poses.back().pose;
        const double cusp_dx = new_cusp.position.x - prev_cusp_pose.position.x;
        const double cusp_dy = new_cusp.position.y - prev_cusp_pose.position.y;
        const double cusp_dyaw = std::fabs(angles::shortest_angular_distance(
          tf2::getYaw(new_cusp.orientation),
          tf2::getYaw(prev_cusp_pose.orientation)));
        same_active_cusp = (std::hypot(cusp_dx, cusp_dy) <= 0.05) && (cusp_dyaw <= 0.10);
        cusp_moved = cusp_dx != 0.0 || cusp_dy != 0.0;
      }
    }
    current_segment_length_ = static_cast<double>(
      utils::pathLength(global_plan_up_to_inversion_));
    updateCurrentSegmentDirection();
    absorbTerminalGoalSnapMicroStub();
  } else {
    inversion_locale_ = 0u;
    updateCurrentSegmentDirection();
  }
  if (!same_active_cusp) {
    handoff_blocked_cycles_ = 0u;
    exhausted_along_track_cycles_ = 0u;
    has_last_exhausted_check_pose_ = false;
    // A different active cusp starts a fresh miss and a fresh segment record.
    resetFailFastState();
    need_segment_entry_ = true;
    has_segment_entry_ = false;
    has_in_gate_since_ = false;
  } else {
    // Same cusp, but its pose may have moved (up to 5 cm): distances measured against the old
    // pose are not comparable, so the next tick rebases the closing baseline (timers kept).
    // Only a miss in progress has a baseline (a new miss sets its own), and an unchanged cusp
    // keeps it; a rebase already pending stays pending.
    ff_rebase_ = ff_rebase_ || (ff_active_ && cusp_moved);
  }
  // The active cusp is always the first cusp of the received plan ([CUSP_PLAN] numbering).
  cusp_index_ = 1u;
  if (enforce_path_inversion_) {
    logCuspPlan();
  }
}

double PathHandler::sideUseXyTolerance(double side_use_tolerance) const
{
  return side_use_tolerance >= 0.0 ?
         side_use_tolerance : static_cast<double>(inversion_xy_tolerance_);
}

void PathHandler::resetFailFastState()
{
  ff_active_ = false;
  ff_rebase_ = false;
}

void PathHandler::setSegmentEntry(const geometry_msgs::msg::PoseStamped & global_pose)
{
  segment_entry_x_ = global_pose.pose.position.x;
  segment_entry_y_ = global_pose.pose.position.y;
  segment_entry_yaw_ = tf2::getYaw(global_pose.pose.orientation);
  has_segment_entry_ = true;
  need_segment_entry_ = false;
}

void PathHandler::logCuspPlan() const
{
  // Same rule as utils::findFirstPathInversion: a negative dot product between consecutive
  // steps marks the middle pose as a cusp.
  const auto & poses = global_plan_.poses;
  // Bound the line: list at most this many cusps, count the rest.
  constexpr size_t kMaxListedCusps = 32u;
  std::string cusps;
  size_t n = 0u;
  for (size_t i = 1; i + 1 < poses.size(); ++i) {
    const float oa_x = poses[i].pose.position.x - poses[i - 1].pose.position.x;
    const float oa_y = poses[i].pose.position.y - poses[i - 1].pose.position.y;
    const float ab_x = poses[i + 1].pose.position.x - poses[i].pose.position.x;
    const float ab_y = poses[i + 1].pose.position.y - poses[i].pose.position.y;
    if ((oa_x * ab_x) + (oa_y * ab_y) < 0.0f && ++n <= kMaxListedCusps) {
      char buf[64];
      std::snprintf(
        buf, sizeof(buf), " %zu:(%.3f,%.3f)", n, poses[i].pose.position.x,
        poses[i].pose.position.y);
      cusps += buf;
    }
  }
  RCLCPP_INFO(logger_,
    "[CUSP_PLAN] poses=%zu frame=%s cusps=%zu%s", poses.size(),
    global_plan_.header.frame_id.c_str(), n, cusps.c_str());
}

void PathHandler::checkHandoffFailFast(
  const geometry_msgs::msg::PoseStamped & global_pose, const HandoffCheck & check,
  bool consumed)
{
  // Eligible miss: segment consumed and the robot outside the active XY gate. XY only: a robot
  // inside the gate but blocked on yaw is the yaw relaxation's business, not a miss.
  // Without a clock (bare unit-test handler) there is no timer and fail-fast never fires.
  if (!consumed || !(check.distance > check.active_xy_tol) || !clock_) {
    resetFailFastState();
    return;
  }
  const rclcpp::Time now = clock_->now();
  // A miss is one continuous run of eligible ticks. A gap longer than the window since the last
  // one (a new goal on the same cusp, a pause) or ROS time going backwards starts a fresh miss,
  // so a stale timer can never fire on the first tick.
  if (ff_active_ &&
    (now < ff_last_tick_ ||
    (now - ff_last_tick_).seconds() > std::max(handoff_fail_fast_window_s_, 0.0)))
  {
    resetFailFastState();
  }
  ff_last_tick_ = now;
  if (!ff_active_) {
    ff_active_ = true;
    ff_start_ = now;
    ff_last_improvement_ = now;
    ff_first_distance_ = check.distance;
    ff_best_distance_ = check.distance;
  } else if (ff_rebase_) {
    // A replan kept this cusp but may have moved it: measure closing from here on.
    ff_best_distance_ = check.distance;
    ff_rebase_ = false;
  } else if ((now - ff_last_improvement_).seconds() <  // NOLINT
    std::max(handoff_fail_fast_window_s_, 0.0) &&
    check.distance < ff_best_distance_ &&
    check.distance <= ff_best_distance_ - std::max(handoff_fail_fast_min_closing_, 0.0))
  {
    // A qualifying improvement restarts the window: the deadline is one window after the
    // last one, not one window after the miss began. It must arrive before the deadline (a
    // late one cannot renew an expired window) and be a real decrease (with min_closing 0 an
    // unchanged distance is not closing).
    ff_best_distance_ = check.distance;
    ff_last_improvement_ = now;
  }
  const double since_improvement = (now - ff_last_improvement_).seconds();
  const double in_miss = (now - ff_start_).seconds();
  if (since_improvement < std::max(handoff_fail_fast_window_s_, 0.0) &&
    in_miss < std::max(handoff_fail_fast_max_s_, 0.0))
  {
    return;
  }

  const auto & cusp_pose = global_plan_up_to_inversion_.poses.back().pose.position;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  RCLCPP_INFO(logger_,
    "[HANDOFF_FAIL_FAST] cusp=%u gate=%s xy=%.4fm(tol=%.3f) along=%.4fm cross=%.4fm "
    "yaw=%.3frad first=%.4fm best=%.4fm miss_s=%.2f since_improve_s=%.2f seg_len=%.3fm "
    "robot=(%.3f,%.3f,%.3f) cusp_pose=(%.3f,%.3f) entry=(%.3f,%.3f,%.3f)",
    cusp_index_, check.gate, check.distance, check.active_xy_tol, check.along, check.cross,
    check.yaw_error, ff_first_distance_, ff_best_distance_, in_miss, since_improvement,
    current_segment_length_,
    global_pose.pose.position.x, global_pose.pose.position.y,
    tf2::getYaw(global_pose.pose.orientation), cusp_pose.x, cusp_pose.y,
    has_segment_entry_ ? segment_entry_x_ : nan,
    has_segment_entry_ ? segment_entry_y_ : nan,
    has_segment_entry_ ? segment_entry_yaw_ : nan);
  const bool by_cap = in_miss >= std::max(handoff_fail_fast_max_s_, 0.0);
  char msg[192];
  std::snprintf(
    msg, sizeof(msg),
    "Cusp hand-off missed (fail-fast, %s): cusp %u at %.3f m > %.3f m gate, "
    "%.2f s without closing, %.2f s in the miss",
    by_cap ? "hard cap" : "window", cusp_index_, check.distance, check.active_xy_tol,
    since_improvement, in_miss);
  // Clear before throwing: setPath() keeps state for a replan whose first cusp is within 5 cm
  // of this one (same_active_cusp), and that replan must start with a fresh timer.
  resetFailFastState();
  throw nav2_core::InvalidPath(msg);
}

void PathHandler::updateCurrentSegmentDirection()
{
  current_segment_is_reverse_ = false;
  const auto & poses = global_plan_up_to_inversion_.poses;
  if (poses.size() < 2u) {
    return;
  }
  for (size_t i = poses.size() - 1u; i >= 1u; --i) {
    const auto & p0 = poses[i - 1u].pose.position;
    const auto & p1 = poses[i].pose.position;
    const double dx = p1.x - p0.x;
    const double dy = p1.y - p0.y;
    if (std::hypot(dx, dy) < 1e-4) {
      continue;
    }
    const double travel_dir = std::atan2(dy, dx);
    const double pose_yaw = tf2::getYaw(poses[i - 1u].pose.orientation);
    current_segment_is_reverse_ =
      std::fabs(angles::shortest_angular_distance(pose_yaw, travel_dir)) > M_PI_2;
    return;
  }
}

void PathHandler::setGoalChecker(nav2_core::GoalChecker * goal_checker)
{
  bool has_tol = false;
  double xy_tol = 0.0;
  bool has_yaw_tol = false;
  double yaw_tol = 0.0;
  if (goal_checker != nullptr) {
    geometry_msgs::msg::Pose pose_tol;
    geometry_msgs::msg::Twist vel_tol;
    if (goal_checker->getTolerances(pose_tol, vel_tol)) {
      const double cand = std::min(pose_tol.position.x, pose_tol.position.y);
      if (std::isfinite(cand) && cand > 0.0) {
        has_tol = true;
        xy_tol = cand;
      }
      const double cand_yaw = std::fabs(tf2::getYaw(pose_tol.orientation));
      if (std::isfinite(cand_yaw) && cand_yaw > 0.0) {
        has_yaw_tol = true;
        yaw_tol = cand_yaw;
      }
    }
  }
  has_active_goal_checker_yaw_tolerance_ = has_yaw_tol;
  active_goal_checker_yaw_tolerance_ = yaw_tol;
  if (has_tol != has_active_goal_checker_xy_tolerance_ ||
    (has_tol && std::fabs(xy_tol - active_goal_checker_xy_tolerance_) > 1e-9))
  {
    has_active_goal_checker_xy_tolerance_ = has_tol;
    active_goal_checker_xy_tolerance_ = xy_tol;
    if (enforce_path_inversion_ && inversion_locale_ != 0u) {
      absorbTerminalGoalSnapMicroStub();
    }
  }
}

bool PathHandler::keepOneStepStrokeAtHandoff() const
{
  const auto & poses = global_plan_.poses;
  const size_t c = static_cast<size_t>(inversion_locale_);
  // C = poses[c - 1] (active cusp), R = poses[c] (stroke end), N = poses[c + 1].
  if (c < 1u || c + 1u >= poses.size()) {
    return false;
  }
  const auto & cp = poses[c - 1u].pose;
  const auto & rp = poses[c].pose;
  const auto & np = poses[c + 1u].pose;
  // Same float dot-product rule as utils::findFirstPathInversion, so "R is a cusp" here agrees
  // exactly with what removePosesAfterFirstInversion will find after the cut.
  const float oa_x = rp.position.x - cp.position.x;
  const float oa_y = rp.position.y - cp.position.y;
  const float ab_x = np.position.x - rp.position.x;
  const float ab_y = np.position.y - rp.position.y;
  if ((oa_x * ab_x) + (oa_y * ab_y) >= 0.0f) {
    return false;  // the segment after the cusp has two or more steps: stock cut keeps it
  }

  // Straight back-and-forth test, in C's frame: heading change and lateral offset of R and N.
  const double c_yaw = tf2::getYaw(cp.orientation);
  const double cos_c = std::cos(c_yaw);
  const double sin_c = std::sin(c_yaw);
  auto lateral = [&](const geometry_msgs::msg::Pose & p) {
      return -(p.position.x - cp.position.x) * sin_c + (p.position.y - cp.position.y) * cos_c;
    };
  const double r_dyaw = angles::shortest_angular_distance(c_yaw, tf2::getYaw(rp.orientation));
  const double n_dyaw = angles::shortest_angular_distance(c_yaw, tf2::getYaw(np.orientation));
  const double r_lat = lateral(rp);
  const double n_lat = lateral(np);
  const double stroke_len = std::hypot(
    rp.position.x - cp.position.x, rp.position.y - cp.position.y);
  const double max_dyaw = std::max(std::fabs(r_dyaw), std::fabs(n_dyaw));
  const double max_lat = std::max(std::fabs(r_lat), std::fabs(n_lat));

  const char * rule = nullptr;
  if (!keep_one_step_strokes_) {
    rule = "keep_one_step_strokes_off";
  } else if (max_dyaw <= one_step_stroke_straight_yaw_tolerance_ &&
    max_lat <= one_step_stroke_straight_lateral_tolerance_)
  {
    rule = "straight_stub";
  }
  // Called after the handoff incremented cusp_index_: the stroke runs from cusp N-1 to cusp N
  // ([CUSP_PLAN] numbering).
  const unsigned int from_cusp = cusp_index_ > 0u ? cusp_index_ - 1u : 0u;
  if (rule != nullptr) {
    RCLCPP_INFO(logger_,
      "[HANDOFF_STROKE_DROP] cusps=%u->%u one-step stroke (%.3f,%.3f)->(%.3f,%.3f) "
      "len=%.3fm dyaw=%.3frad lat=%.4fm rule=%s (straight tol yaw=%.3frad lat=%.4fm)",
      from_cusp, cusp_index_, cp.position.x, cp.position.y, rp.position.x, rp.position.y,
      stroke_len, max_dyaw, max_lat, rule, one_step_stroke_straight_yaw_tolerance_,
      one_step_stroke_straight_lateral_tolerance_);
    return false;
  }
  RCLCPP_INFO(logger_,
    "[HANDOFF_STROKE_KEEP] cusps=%u->%u one-step stroke (%.3f,%.3f)->(%.3f,%.3f) "
    "len=%.3fm dyaw=%.3frad lat=%.4fm rule=keep_one_step_strokes",
    from_cusp, cusp_index_, cp.position.x, cp.position.y, rp.position.x, rp.position.y,
    stroke_len, max_dyaw, max_lat);
  return true;
}

void PathHandler::absorbTerminalGoalSnapMicroStub()
{
  terminal_stub_aligned_ = false;
  if (!enforce_path_inversion_ || inversion_locale_ == 0u ||
    static_cast<size_t>(inversion_locale_) >= global_plan_.poses.size())
  {
    return;
  }

  if (has_cusp_original_orientation_) {
    global_plan_.poses[inversion_locale_ - 1u].pose.orientation = cusp_original_orientation_;
    if (!global_plan_up_to_inversion_.poses.empty()) {
      global_plan_up_to_inversion_.poses.back().pose.orientation = cusp_original_orientation_;
    }
  }

  nav_msgs::msg::Path post_cusp_tail;
  post_cusp_tail.header = global_plan_.header;
  post_cusp_tail.poses.assign(
    global_plan_.poses.begin() + (inversion_locale_ - 1u),
    global_plan_.poses.end());
  nav_msgs::msg::Path tail_up_to_inv = post_cusp_tail;
  const unsigned int next_inv = utils::removePosesAfterFirstInversion(tail_up_to_inv);
  const double tail_length = static_cast<double>(utils::pathLength(post_cusp_tail));
  const auto & cusp_pose = global_plan_.poses[inversion_locale_ - 1u];
  const auto & goal_pose = global_plan_.poses.back();
  const double goal_dist = std::hypot(
    goal_pose.pose.position.x - cusp_pose.pose.position.x,
    goal_pose.pose.position.y - cusp_pose.pose.position.y);
  const double goal_yaw_diff = std::fabs(angles::shortest_angular_distance(
    tf2::getYaw(cusp_pose.pose.orientation),
    tf2::getYaw(goal_pose.pose.orientation)));

  const double effective_goal_xy_tol =
    has_active_goal_checker_xy_tolerance_ ?
    active_goal_checker_xy_tolerance_ :
    goal_checker_xy_tolerance_;
  const double max_stub_len = std::min(terminal_stub_max_length_, micro_cusp_length_threshold_);
  const double max_goal_dist = std::min(
    max_stub_len,
    std::min(sideUseXyTolerance(terminal_stub_xy_tolerance_), effective_goal_xy_tol));
  const double max_yaw_diff = std::min(
    terminal_stub_max_yaw_diff_,
    static_cast<double>(inversion_yaw_tolerance_) * micro_cusp_yaw_scale_);

  if (next_inv == 0u &&
    tail_length <= max_stub_len &&
    tail_length < current_segment_length_ &&
    goal_dist <= max_goal_dist &&
    goal_yaw_diff <= max_yaw_diff)
  {
    // Stamp the final goal's orientation onto the cusp pose while keeping the
    // cusp active (inversion_locale_ != 0u) so ghost-path continuation remains
    // active during the approach and aligns the robot to the final goal yaw,
    // and inhibit handoff pruning into the micro-stub via terminal_stub_aligned_.
    const auto goal_orientation = goal_pose.pose.orientation;
    global_plan_.poses[inversion_locale_ - 1u].pose.orientation = goal_orientation;
    if (!global_plan_up_to_inversion_.poses.empty()) {
      global_plan_up_to_inversion_.poses.back().pose.orientation = goal_orientation;
    }
    terminal_stub_aligned_ = true;
    RCLCPP_DEBUG(logger_,
      "[TERMINAL_STUB_ALIGNED] Aligned cusp yaw to goal over %.3fm terminal stub "
      "(%zu pts, goal_dist=%.3fm, yaw_diff=%.3frad); active segment len=%.3fm",
      tail_length, post_cusp_tail.poses.size() - 1u, goal_dist, goal_yaw_diff,
      current_segment_length_);
  }
}

nav_msgs::msg::Path & PathHandler::getPath() {return global_plan_;}

void PathHandler::prunePlan(nav_msgs::msg::Path & plan, const PathIterator end)
{
  plan.poses.erase(plan.poses.begin(), end);
}

geometry_msgs::msg::PoseStamped PathHandler::getTransformedGoal(
  const builtin_interfaces::msg::Time & stamp)
{
  auto goal = global_plan_.poses.back();
  goal.header.frame_id = global_plan_.header.frame_id;
  goal.header.stamp = stamp;
  if (goal.header.frame_id.empty()) {
    throw nav2_core::ControllerTFError("Goal pose has an empty frame_id");
  }
  geometry_msgs::msg::PoseStamped transformed_goal;
  if (!transformPose(costmap_->getGlobalFrameID(), goal, transformed_goal)) {
    throw nav2_core::ControllerTFError("Unable to transform goal pose into costmap frame");
  }
  return transformed_goal;
}

bool PathHandler::isWithinInversionTolerances(
  const geometry_msgs::msg::PoseStamped & robot_pose,
  bool * handoff_blocked_by_along_track,
  double * along_track_remaining_output,
  HandoffCheck * check) const
{
  if (handoff_blocked_by_along_track) {
    *handoff_blocked_by_along_track = false;
  }
  if (along_track_remaining_output) {
    *along_track_remaining_output = 0.0;
  }

  // Keep full path if we are within tolerance of the inversion pose
  const auto last_pose = global_plan_up_to_inversion_.poses.back();
  float distance = hypotf(
    robot_pose.pose.position.x - last_pose.pose.position.x,
    robot_pose.pose.position.y - last_pose.pose.position.y);

  float angle_distance = angles::shortest_angular_distance(
    tf2::getYaw(robot_pose.pose.orientation),
    tf2::getYaw(last_pose.pose.orientation));

  // Relax yaw tolerance for micro-cusps: segments shorter than the threshold
  // can need relaxed yaw alignment at arrival. Their length alone does not
  // make them disposable: a fresh short reverse leg may be a positioning stroke.
  // For intermediate short segments (15-30 cm), retain micro-cusp yaw
  // relaxation with <= 2 remaining poses. The along-track guard below
  // separately prevents handoff while a positioning leg remains unconsumed.
  const bool is_micro_cusp =
    (current_segment_length_ < micro_cusp_length_threshold_) &&
    (current_segment_length_ <= sideUseXyTolerance(micro_cusp_xy_tolerance_) ||
    global_plan_up_to_inversion_.poses.size() <= 2u);
  const double effective_yaw_tol = is_micro_cusp ?
    inversion_yaw_tolerance_ * micro_cusp_yaw_scale_ :
    inversion_yaw_tolerance_;

  // Layer 1 (cusp handoff deadlock, notes/cusp_handoff_fix_plan.md): each
  // consecutive blocked cycle (xy met, yaw not) widens the yaw gate toward a
  // cap, so a heading error the robot cannot correct in place cannot block the
  // handoff forever. Safe to relax now that PathAlignCritic with path
  // orientations supplies the corrective signal after handoff.
  // Floor at effective_yaw_tol: with a large micro_cusp_yaw_scale the scaled
  // tolerance can exceed the cap, and min(cap, ...) alone would TIGHTEN the
  // micro gate (review finding, 2026-09-25).
  const double relaxed_yaw_tol = std::max(
    effective_yaw_tol,
    std::min(
      handoff_yaw_relax_cap_,
      effective_yaw_tol +
      handoff_yaw_relax_per_cycle_ * static_cast<double>(handoff_blocked_cycles_)));

  // When the pre-cusp segment has been completely consumed by prunePlan()
  // (<= 1 pose remaining in global_plan_up_to_inversion_) and is not a
  // terminal-stub-aligned goal pose, distinguish genuine lateral cusp
  // exhaustion (robot has arrived at/abeam of the cusp or lateral offset
  // dominates over remaining along-track distance inside inversion_xy_tolerance_)
  // from premature longitudinal pruning on a sparse path (where the robot is
  // still longitudinally short of the cusp along-track).
  const double cusp_yaw = tf2::getYaw(last_pose.pose.orientation);
  const double travel_yaw = current_segment_is_reverse_ ?
    angles::normalize_angle(cusp_yaw + M_PI) : cusp_yaw;
  const double dx_to_cusp = last_pose.pose.position.x - robot_pose.pose.position.x;
  const double dy_to_cusp = last_pose.pose.position.y - robot_pose.pose.position.y;
  const double along_track_remaining =
    dx_to_cusp * std::cos(travel_yaw) + dy_to_cusp * std::sin(travel_yaw);
  const double cross_track_offset = std::fabs(
    -dx_to_cusp * std::sin(travel_yaw) + dy_to_cusp * std::cos(travel_yaw));

  const bool is_segment_exhausted =
    (global_plan_up_to_inversion_.poses.size() <= 1u) && !terminal_stub_aligned_;
  const bool is_lateral_exhausted = is_segment_exhausted &&
    (along_track_remaining <= exhausted_along_track_threshold_ ||
    (along_track_remaining <= static_cast<double>(inversion_xy_tolerance_) &&
    cross_track_offset > along_track_remaining));
  const double active_xy_tol = is_lateral_exhausted ?
    std::max(static_cast<double>(inversion_xy_tolerance_), exhausted_cusp_xy_tolerance_) :
    static_cast<double>(inversion_xy_tolerance_);
  const double active_yaw_tol = is_lateral_exhausted ?
    std::max(relaxed_yaw_tol, exhausted_cusp_yaw_tolerance_) :
    relaxed_yaw_tol;

  // Count actual motion steps (not stationary calls) when laterally offset on
  // an exhausted segment with remaining along-track distance > threshold.
  if (is_lateral_exhausted && distance <= active_xy_tol &&
    along_track_remaining > exhausted_along_track_threshold_)
  {
    const double robot_x = robot_pose.pose.position.x;
    const double robot_y = robot_pose.pose.position.y;
    const double robot_yaw = tf2::getYaw(robot_pose.pose.orientation);
    if (!has_last_exhausted_check_pose_) {
      has_last_exhausted_check_pose_ = true;
      last_exhausted_check_x_ = robot_x;
      last_exhausted_check_y_ = robot_y;
      last_exhausted_check_yaw_ = robot_yaw;
      exhausted_along_track_cycles_ = 1u;
    } else {
      const double step_dist = std::hypot(
        robot_x - last_exhausted_check_x_, robot_y - last_exhausted_check_y_);
      const double step_yaw = std::fabs(
        angles::shortest_angular_distance(robot_yaw, last_exhausted_check_yaw_));
      if (step_dist >= 1e-3 || step_yaw >= 1e-3) {
        last_exhausted_check_x_ = robot_x;
        last_exhausted_check_y_ = robot_y;
        last_exhausted_check_yaw_ = robot_yaw;
        ++exhausted_along_track_cycles_;
      }
    }
  } else {
    exhausted_along_track_cycles_ = 0u;
    has_last_exhausted_check_pose_ = false;
  }
  // Protect unconsumed positioning strokes even when the entire segment fits
  // inside the XY arrival radius. Otherwise a replan's short reverse setup can
  // be handed off at its starting pose, before the optimizer ever sees it.
  // A kept one-step stroke (#631) keeps the unexhausted along-track guard even once it has
  // collapsed to [R]: its whole length is "the last step", so the exhausted threshold would
  // release it with up to exhausted_along_track_threshold of the stroke undriven.
  const bool premature_along_track =
    (kept_stroke_active_ && along_track_remaining > cusp_along_track_threshold_) ||
    ((!is_segment_exhausted && along_track_remaining > cusp_along_track_threshold_) ||
    (is_segment_exhausted && !is_lateral_exhausted &&
    along_track_remaining > cusp_along_track_threshold_) ||
    (is_lateral_exhausted && along_track_remaining > exhausted_along_track_threshold_ &&
    exhausted_along_track_cycles_ <=
    static_cast<unsigned int>(std::max(exhausted_along_track_hold_cycles_, 0))));
  if (handoff_blocked_by_along_track) {
    *handoff_blocked_by_along_track = premature_along_track;
  }
  if (along_track_remaining_output) {
    *along_track_remaining_output = along_track_remaining;
  }

  const bool standard_result = !premature_along_track &&
    distance <= inversion_xy_tolerance_ &&
    std::fabs(angle_distance) <= relaxed_yaw_tol;
  bool result = !premature_along_track &&
    distance <= active_xy_tol &&
    std::fabs(angle_distance) <= active_yaw_tol;
  if (check) {
    check->distance = distance;
    check->yaw_error = std::fabs(angle_distance);
    check->along = along_track_remaining;
    check->cross = cross_track_offset;
    check->active_xy_tol = active_xy_tol;
    check->gate = (is_lateral_exhausted && !standard_result) ? "exhausted" :
      (is_micro_cusp ? "micro" : "normal");
  }

  if (premature_along_track && distance <= active_xy_tol &&
    std::fabs(angle_distance) <= active_yaw_tol && clock_)
  {
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
      "[HANDOFF_ALONG_TRACK_BLOCKED] xy=%.4fm yaw=%.3frad "
      "along=%.4fm cross=%.4fm seg_len=%.3fm exhausted=%d",
      distance, std::fabs(angle_distance), along_track_remaining,
      cross_track_offset, current_segment_length_, is_segment_exhausted);
  }

  if (!result && distance <= active_xy_tol && std::fabs(angle_distance) > active_yaw_tol) {
    ++handoff_blocked_cycles_;
    // clock_ is only set by initialize(); guard so the tolerance check stays
    // callable on a bare PathHandler (unit tests construct it without a node —
    // dereferencing the null clock here was a SIGSEGV in path_handler_test).
    if (clock_) {
      RCLCPP_INFO_THROTTLE(logger_, *clock_, 500,
        "[HANDOFF_BLOCKED] xy=%.4fm(<%.2f) yaw=%.3frad(need<%.2f%s) "
        "seg_len=%.3fm blocked=%u",
        distance, active_xy_tol,
        std::fabs(angle_distance), active_yaw_tol,
        is_micro_cusp ? " MICRO" : (is_lateral_exhausted ? " EXHAUSTED" : ""),
        current_segment_length_, handoff_blocked_cycles_);
    }
  } else if (result || distance > active_xy_tol) {
    // Unlocked, or left the xy tolerance: relaxation must not bank across
    // separate approaches.
    handoff_blocked_cycles_ = 0u;
    if (result && is_lateral_exhausted && !standard_result) {
      RCLCPP_INFO(logger_,
        "[HANDOFF_EXHAUSTED] xy=%.4fm(tol=%.2f) yaw=%.3frad(tol=%.2f) seg_len=%.3fm",
        distance, active_xy_tol, std::fabs(angle_distance), active_yaw_tol,
        current_segment_length_);
    } else if (result && is_micro_cusp) {
      RCLCPP_INFO(logger_,
        "[HANDOFF_MICRO] xy=%.4fm yaw=%.3frad(tol=%.2f) seg_len=%.3fm",
        distance, std::fabs(angle_distance), active_yaw_tol,
        current_segment_length_);
    }
  }
  return result;
}

bool PathHandler::computeEscapeHeading(double & heading) const
{
  // Layer 2: after enough consecutive blocked cycles, offer the optimizer the
  // FUTURE — the travel direction of the segment after the cusp — instead of
  // more extrapolation of the segment it has already consumed. Plan frame.
  if (handoff_escape_after_cycles_ <= 0 ||  // policy disabled
    inversion_locale_ == 0u ||
    handoff_blocked_cycles_ < static_cast<unsigned int>(handoff_escape_after_cycles_) ||
    static_cast<size_t>(inversion_locale_) >= global_plan_.poses.size())
  {
    return false;
  }
  const auto & cusp = global_plan_.poses[inversion_locale_ - 1].pose.position;
  const auto & next = global_plan_.poses[inversion_locale_].pose.position;
  const double dx = next.x - cusp.x;
  const double dy = next.y - cusp.y;
  if (std::hypot(dx, dy) < 1e-6) {
    return false;
  }
  heading = std::atan2(dy, dx);
  return true;
}

}  // namespace mppi
