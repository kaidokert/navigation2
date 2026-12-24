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

#ifndef NAV2_MPPI_CONTROLLER__OPTIMIZER_HPP_
#define NAV2_MPPI_CONTROLLER__OPTIMIZER_HPP_

#include <array>
#include <chrono>
#include <deque>
#include <limits>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <optional>

// xtensor creates warnings that needs to be ignored as we are building with -Werror
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>
#pragma GCC diagnostic pop

#include "rclcpp_lifecycle/lifecycle_node.hpp"

#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_core/goal_checker.hpp"
#include "nav2_core/controller_exceptions.hpp"

#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav2_critics_msgs/msg/mppi_cycle.hpp"
#include "nav2_critics_msgs/msg/mppi_rejection.hpp"

#include "nav2_mppi_controller/models/optimizer_settings.hpp"
#include "nav2_mppi_controller/motion_models.hpp"
#include "nav2_mppi_controller/critic_manager.hpp"
#include "nav2_mppi_controller/models/state.hpp"
#include "nav2_mppi_controller/models/trajectories.hpp"
#include "nav2_mppi_controller/models/path.hpp"
#include "nav2_mppi_controller/tools/noise_generator.hpp"
#include "nav2_mppi_controller/tools/parameters_handler.hpp"
#include "nav2_mppi_controller/tools/utils.hpp"

namespace mppi
{

/**
 * @class mppi::Optimizer
 * @brief Main algorithm optimizer of the MPPI Controller
 */
class Optimizer
{
public:
  /**
    * @brief Constructor for mppi::Optimizer
    */
  Optimizer() = default;

  /**
   * @brief Destructor for mppi::Optimizer
   */
  ~Optimizer() {shutdown();}


  /**
   * @brief Initializes optimizer on startup
   * @param parent WeakPtr to node
   * @param name Name of plugin
   * @param costmap_ros Costmap2DROS object of environment
   * @param dynamic_parameter_handler Parameter handler object
   */
  void initialize(
    rclcpp_lifecycle::LifecycleNode::WeakPtr parent, const std::string & name,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
    ParametersHandler * dynamic_parameters_handler);

  /**
   * @brief Shutdown for optimizer at process end
   */
  void shutdown();

  /**
   * @brief Activate optimizer (activate critic manager publishers)
   */
  void on_activate();

  /**
   * @brief Deactivate optimizer (deactivate critic manager publishers)
   */
  void on_deactivate();

  /**
   * @brief Compute control using MPPI algorithm
   * @param robot_pose Pose of the robot at given time
   * @param robot_speed Speed of the robot at given time
   * @param plan Path plan to track
   * @param goal_checker Object to check if goal is completed
   * @return TwistStamped of the MPPI control
   */
  geometry_msgs::msg::TwistStamped evalControl(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed, const nav_msgs::msg::Path & plan,
    const geometry_msgs::msg::Pose & goal, nav2_core::GoalChecker * goal_checker);

  /**
   * @brief Get the trajectories generated in a cycle for visualization
   * @return Set of trajectories evaluated in cycle
   */
  models::Trajectories & getGeneratedTrajectories();

  /**
   * @brief Get the optimal trajectory for a cycle for visualization
   * @return Optimal trajectory
   */
  xt::xtensor<float, 2> getOptimizedTrajectory();

  /**
   * @brief Set the maximum speed based on the speed limits callback
   * @param speed_limit Limit of the speed for use
   * @param percentage Whether the speed limit is absolute or relative
   */
  void setSpeedLimit(double speed_limit, bool percentage);

  /**
   * @brief Reset the optimization problem to initial conditions
   * @param Whether to reset the constraints to its base values
   * @param reset_in_flight Whether to forget the published commands still in flight (actuation
   * delay model). Only the in-cycle fallback() retry keeps them: they were already sent.
   */
  void reset(bool reset_dynamic_speed_limits = true, bool reset_in_flight = true);

  /**
   * @brief Reset internal state of all loaded critics on new plan or task reset
   */
  void resetCritics();

  /**
   * @brief Notify all loaded critics that a new global plan arrived via setPlan()
   * @param plan Incoming global plan in its original frame before pruning
   */
  void onNewPlan(const nav_msgs::msg::Path & plan = nav_msgs::msg::Path{});

protected:
  /**
   * @brief Main function to generate, score, and return trajectories
   */
  void optimize(bool diag = false);

  /**
   * @brief Prepare state information on new request for trajectory rollouts
   * @param robot_pose Pose of the robot at given time
   * @param robot_speed Speed of the robot at given time
   * @param plan Path plan to track
   * @param goal_checker Object to check if goal is completed
   */
  void prepare(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed,
    const nav_msgs::msg::Path & plan,
    const geometry_msgs::msg::Pose & goal, nav2_core::GoalChecker * goal_checker);

  /**
   * @brief Obtain the main controller's parameters
   */
  void getParams();

  /**
   * @brief Set the motion model of the vehicle platform
   * @param model Model string to use
   */
  void setMotionModel(const std::string & model);

  /**
   * @brief Shift the optimal control sequence after processing for
   * next iterations initial conditions after execution
   */
  void shiftControlSequence();

  /**
   * @brief updates generated trajectories with noised trajectories
   * from the last cycle's optimal control
   */
  void generateNoisedTrajectories();

  /**
   * @brief Apply hard vehicle constraints on control sequence
   */
  void applyControlSequenceConstraints();

  /**
   * @brief The hard vehicle constraints of applyControlSequenceConstraints() on any sequence
   */
  void constrainSequence(models::ControlSequence & sequence) const;

  /**
   * @brief  Update velocities in state
   * @param state fill state with velocities on each step
   */
  void updateStateVelocities(models::State & state) const;

  /**
   * @brief  Update initial velocity in state
   * @param state fill state
   */
  void updateInitialStateVelocities(models::State & state) const;

  /**
   * @brief predict velocities in state using model
   * for time horizon equal to timesteps
   * @param state fill state
   */
  void propagateStateVelocitiesFromInitials(models::State & state) const;

  /**
   * @brief Actuation-delay propagation (wz/vx_delay_s, wz/vx_lag_s; all default 0 = off).
   * Commands are indexed by send time: send index s >= 0 is state.cvx/cwz column
   * first_cmd_col + s (s = 0 is the command published this cycle); s < 0 are the commands
   * already published and still in flight (in_flight_, newest last; the measured velocity
   * when fewer are known). For a channel with delay steps D, rollout step j >= 1 is driven by
   * send index j - D through the first-order lag; column 0 stays the measured velocity.
   * With the model on, both channels take this path: a channel with delay and lag both 0 gets
   * the stock timing (D = 2 with the control-sequence shift, alpha 1), so the two stay aligned.
   * With limit, candidate commands are acceleration-limited against the previous command in
   * send order, in place (the rollouts); the final check passes false and reads its sequence
   * as published. Physical velocities are written to state.vx/wz only. The motion model's
   * rollout projection (Ackermann cone) runs afterwards on the physical velocities.
   * @param state State with candidate commands
   * @param first_cmd_col Column of send index 0: offset in optimize(), 0 in the final check
   * (its sequence is already shifted by offset)
   * @param limit Whether to acceleration-limit the candidate commands in place
   */
  void propagateDelayed(models::State & state, size_t first_cmd_col, bool limit) const;

  /// With the model on: slot 0 of the sequence = the last published command (the send-order
  /// start the rollouts were limited from), so constrainSequence limits what is published the same way.
  void pinSequenceToSent(models::ControlSequence & sequence) const;

  /// The newest published command, or the measured velocity when none is in flight.
  float lastSentVx(float measured) const;
  float lastSentWz(float measured) const;

  /// Rollout propagation (stock, or the actuation-delay model with slot 0 pinned when shifting).
  void propagateRollouts(models::State & state) const;

  /// The final check's propagation of its already-shifted sequence (stock or delay model).
  void propagateFinalCheck(models::State & predicted) const;

  /// Remember a published command (the actuation-delay model's in-flight buffer).
  void pushInFlight(float vx, float wz);

  /// This cycle's command, committed to the buffer by commitInFlight() once the cycle's trace
  /// (which re-runs the final check against the pre-cycle buffer) is published.
  void queueInFlight(float vx, float wz);
  void commitInFlight();

  /// Forget the in-flight buffer after an idle gap (ROS clock; a clock jump back is a gap).
  void expireInFlight();

  /**
   * @brief Rollout velocities in state to poses
   * @param trajectories to rollout
   * @param state fill state
   */
  void integrateStateVelocities(
    models::Trajectories & trajectories,
    const models::State & state) const;

  /**
   * @brief Rollout velocities in state to poses
   * @param trajectories to rollout
   * @param state fill state
   */
  void integrateStateVelocities(
    xt::xtensor<float, 2> & trajectories,
    const xt::xtensor<float, 2> & state) const;

  /**
   * @brief Update control sequence with state controls weighted by costs
   * using softmax function
   */
  void updateControlSequence(bool diag = false);

  /**
   * @brief Convert control sequence to a twist commant
   * @param stamp Timestamp to use
   * @return TwistStamped of command to send to robot base
   */
  geometry_msgs::msg::TwistStamped
  getControlFromSequenceAsTwist(const builtin_interfaces::msg::Time & stamp);

  /**
   * @brief Check the actual emitted control sequence using the measured state.
   */
  bool controlSequenceCollisionFree() const;

  /**
   * @brief Where a collision check failed (diagnostics only).
   * first_index: -2 none, -1 the current pose, else forecast index 0..time_steps.
   */
  struct CollisionReport
  {
    int first_index{-4};
    double cell_x{std::numeric_limits<double>::quiet_NaN()};
    double cell_y{std::numeric_limits<double>::quiet_NaN()};
    uint8_t cell_cost{0};
    std::vector<double> forecast_x, forecast_y, forecast_yaw;
  };

  /**
   * @brief The final collision check applied to any sequence. controlSequenceCollisionFree()
   * is this check on control_sequence_ with the production shift.
   * @param report When set, filled with the forecast and the first failing pose and cell.
   */
  bool sequenceCollisionFree(
    const models::ControlSequence & sequence, bool shift, CollisionReport * report) const;

  /**
   * @brief Rollout ranking order by total cost (trace dumps and the final-check fallback):
   * finite costs ascending, every non-finite cost after every finite one. A strict weak order
   * even when costs are NaN.
   */
  static bool traceCostRanksBefore(float a, float b)
  {
    // Exponent bits, not std::isfinite: this package builds with -ffast-math.
    const auto finite = [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        return (u & 0x7f800000u) != 0x7f800000u;
      };
    const bool fa = finite(a), fb = finite(b);
    return fa && fb ? a < b : fa && !fb;
  }

  bool sequenceFinite(const models::ControlSequence & sequence) const;

  /**
   * @brief Publish the optional per-cycle record and rejection dump (FollowPath.trace_cycles,
   * FollowPath.trace_rejections; both default false). Read-only with respect to control.
   */
  void publishTrace(uint8_t result, const geometry_msgs::msg::TwistStamped * command);
  void publishTraceUnguarded(uint8_t result, const geometry_msgs::msg::TwistStamped * command);

  /**
   * @brief Apply final constraints and veto colliding output before conversion.
   */
  geometry_msgs::msg::TwistStamped
  getValidatedControlFromSequenceAsTwist(const builtin_interfaces::msg::Time & stamp);

  bool controlSequenceFinite() const;

  /**
   * @brief Whether the motion model is holonomic
   * @return Bool if holonomic to populate `y` axis of state
   */
  bool isHolonomic() const;

  /**
   * @brief Using control frequence and time step size, determine if trajectory
   * offset should be used to populate initial state of the next cycle
   */
  void setOffset(double controller_frequency);

  /**
   * @brief Perform fallback behavior to try to recover from a set of trajectories in collision
   * @param fail Whether the system failed to recover from
   */
  bool fallback(bool fail);

  /**
   * @brief Final-check fallback (final_check_fallback_rollouts > 0): try the cheapest sampled
   * rollouts under the same constraints and final check. On success control_sequence_ holds the
   * passing sequence and fallback_rank_ its cost rank; on failure control_sequence_ is unchanged.
   * @return true when a rollout passed
   */
  bool tryRolloutFallback();

protected:
  rclcpp_lifecycle::LifecycleNode::WeakPtr parent_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  nav2_costmap_2d::Costmap2D * costmap_;
  std::string name_;

  std::shared_ptr<MotionModel> motion_model_;

  ParametersHandler * parameters_handler_;
  CriticManager critic_manager_;
  NoiseGenerator noise_generator_;
  int diag_tick_{0};
  size_t retry_attempt_counter_{0};

  models::OptimizerSettings settings_;

  models::State state_;
  models::ControlSequence control_sequence_;
  std::array<mppi::models::Control, 4> control_history_;
  models::Trajectories generated_trajectories_;
  models::Path path_;
  geometry_msgs::msg::Pose goal_;
  xt::xtensor<float, 1> costs_;

  // GENERIC, default 0 (off): when the final check rejects the emitted mean, try up to this many
  // of the last iteration's sampled rollouts, cheapest first, under the same constraints and the
  // same final check, and emit the first that passes instead of stopping.
  int final_check_fallback_rollouts_{0};
  static constexpr int kMaxFallbackRollouts = 64;  // GENERIC bound on final checks per cycle
  int fallback_rank_{-1};  // cost rank of the rollout the fallback emitted this cycle, else -1
  rclcpp::Clock fallback_warn_clock_{RCL_STEADY_TIME};  // throttles the fallback warning

  // Actuation-delay model (FollowPath.{vx,wz}_delay_s / _lag_s, ROBOT, default 0 = off; read-only).
  // delay_s: total time from publishing a command until it acts, rounded to model_dt steps
  // (steps = max(1, round(delay_s / model_dt))). lag_s: first-order lag after the delay.
  struct DelayChannel
  {
    bool active{false};
    size_t steps{0};
    float alpha{1.0f};
  };
  DelayChannel vx_delay_, wz_delay_;
  bool delay_active_{false};
  std::deque<std::array<float, 2>> in_flight_;  // published (vx, wz), newest last
  std::optional<std::array<float, 2>> in_flight_pending_;  // this cycle's, until committed
  std::optional<rclcpp::Time> in_flight_stamp_;  // ROS-clock time of the newest entry
  float in_flight_gap_s_{0.15f};  // idle gap that forgets in_flight_ (3 x model_dt)

  // Optional diagnostics (FollowPath.trace_cycles / trace_rejections, GENERIC, default false)
  bool trace_cycles_{false};
  bool trace_rejections_{false};
  double trace_collapse_fraction_{0.0};
  double trace_collapse_min_speed_{0.05};
  double trace_collapse_min_interval_s_{0.5};
  std::optional<rclcpp::Time> trace_last_collapse_dump_;
  double trace_stall_speed_{0.0};
  double trace_stall_min_interval_s_{1.0};
  std::optional<rclcpp::Time> trace_last_stall_dump_;
  // The batch the critics failed (all collide) in the first failing iteration of the cycle's
  // first attempt, kept for the RESULT_ALL_ROLLOUTS_COLLIDE dump: later iterations skip the
  // critics once the fail flag is set, and the retry reset() zeroes state_.
  xt::xtensor<float, 2> trace_fail_cvx_, trace_fail_cwz_, trace_fail_cvy_;
  std::vector<std::string> trace_fail_critic_names_;
  std::vector<xt::xtensor<float, 1>> trace_fail_critic_costs_;
  xt::xtensor<float, 1> trace_fail_total_costs_, trace_fail_softmax_;
  uint64_t trace_cycle_{0};
  rclcpp_lifecycle::LifecyclePublisher<nav2_critics_msgs::msg::MppiCycle>::SharedPtr
    trace_cycle_pub_;
  rclcpp_lifecycle::LifecyclePublisher<nav2_critics_msgs::msg::MppiRejection>::SharedPtr
    trace_rejection_pub_;
  builtin_interfaces::msg::Time trace_plan_stamp_;
  size_t trace_plan_size_{0};
  nav_msgs::msg::Path trace_plan_;
  models::ControlSequence trace_warm_, trace_opt_, trace_smooth_, trace_final_;
  CollisionReport trace_report_;
  bool trace_final_nonfinite_{false};
  // Steady-clock start of the current evalControl, and the optimize/fallback loop duration
  // (s, -1 = not reached).
  std::chrono::steady_clock::time_point trace_eval_start_{};
  double trace_optimize_wall_s_{-1.0};
  xt::xtensor<float, 1> trace_total_costs_;
  xt::xtensor<float, 1> trace_softmax_;

  CriticData critics_data_ = {
    state_, generated_trajectories_, path_, goal_,
    costs_, settings_.model_dt, false, nullptr, nullptr,
    std::nullopt, std::nullopt};  /// Caution, keep references

  rclcpp::Logger logger_{rclcpp::get_logger("MPPIController")};
};

}  // namespace mppi

#endif  // NAV2_MPPI_CONTROLLER__OPTIMIZER_HPP_
