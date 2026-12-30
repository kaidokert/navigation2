// Copyright (c) 2020, Samsung Research America
// Copyright (c) 2023, Open Navigation LLC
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

#include <string>
#include <memory>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <chrono>

#include "Eigen/Core"
#include "nav2_smac_planner/distance_heuristic_cache.hpp"
#include "nav2_smac_planner/fatal_log_format.hpp"
#include "nav2_smac_planner/smac_planner_hybrid.hpp"
#include "nav2_core/planner_exceptions.hpp"

// #define BENCHMARK_TESTING

namespace nav2_smac_planner
{

namespace
{
class ScopeExit
{
public:
  explicit ScopeExit(std::function<void()> callback)
  : callback_(std::move(callback))
  {}

  ~ScopeExit()
  {
    try {
      callback_();
    } catch (...) {
      // Diagnostic publication must never change the planner result.
    }
  }

  ScopeExit(const ScopeExit &) = delete;
  ScopeExit & operator=(const ScopeExit &) = delete;

private:
  std::function<void()> callback_;
};
}  // namespace

using namespace std::chrono;  // NOLINT
using rcl_interfaces::msg::ParameterType;
using std::placeholders::_1;

SmacPlannerHybrid::SmacPlannerHybrid()
: _a_star(nullptr),
  _collision_checker(nullptr, 1, nullptr),
  _smoother(nullptr),
  _costmap(nullptr),
  _costmap_ros(nullptr),
  _costmap_downsampler(nullptr)
{
}

SmacPlannerHybrid::~SmacPlannerHybrid()
{
  RCLCPP_INFO(
    _logger, "Destroying plugin %s of type SmacPlannerHybrid",
    _name.c_str());
}

void SmacPlannerHybrid::configure(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
  std::string name, std::shared_ptr<tf2_ros::Buffer>/*tf*/,
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  _node = parent;
  auto node = parent.lock();
  _logger = node->get_logger();
  _clock = node->get_clock();
  _costmap = costmap_ros->getCostmap();
  _costmap_ros = costmap_ros;
  _configured_resolution = _costmap->getResolution();
  _configured_size_x = _costmap->getSizeInCellsX();
  _configured_size_y = _costmap->getSizeInCellsY();
  _name = name;
  _global_frame = costmap_ros->getGlobalFrameID();

  RCLCPP_INFO(_logger, "Configuring %s of type SmacPlannerHybrid", name.c_str());

  int angle_quantizations;
  bool smooth_path;

  // General planner params
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".downsample_costmap", rclcpp::ParameterValue(false));
  node->get_parameter(name + ".downsample_costmap", _downsample_costmap);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".downsampling_factor", rclcpp::ParameterValue(1));
  node->get_parameter(name + ".downsampling_factor", _downsampling_factor);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".angle_quantization_bins", rclcpp::ParameterValue(72));
  node->get_parameter(name + ".angle_quantization_bins", angle_quantizations);
  _angle_bin_size = 2.0 * M_PI / angle_quantizations;
  _angle_quantizations = static_cast<unsigned int>(angle_quantizations);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".tolerance", rclcpp::ParameterValue(0.25));
  _tolerance = static_cast<float>(node->get_parameter(name + ".tolerance").as_double());
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".allow_unknown", rclcpp::ParameterValue(true));
  node->get_parameter(name + ".allow_unknown", _allow_unknown);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".max_iterations", rclcpp::ParameterValue(1000000));
  node->get_parameter(name + ".max_iterations", _max_iterations);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".max_on_approach_iterations", rclcpp::ParameterValue(1000));
  node->get_parameter(name + ".max_on_approach_iterations", _max_on_approach_iterations);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".terminal_checking_interval", rclcpp::ParameterValue(5000));
  node->get_parameter(name + ".terminal_checking_interval", _terminal_checking_interval);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".smooth_path", rclcpp::ParameterValue(true));
  node->get_parameter(name + ".smooth_path", smooth_path);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".minimum_turning_radius", rclcpp::ParameterValue(0.4));
  node->get_parameter(name + ".minimum_turning_radius", _minimum_turning_radius_global_coords);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".allow_primitive_interpolation", rclcpp::ParameterValue(false));
  node->get_parameter(
    name + ".allow_primitive_interpolation", _search_info.allow_primitive_interpolation);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".cache_obstacle_heuristic", rclcpp::ParameterValue(false));
  node->get_parameter(name + ".cache_obstacle_heuristic", _search_info.cache_obstacle_heuristic);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".reverse_penalty", rclcpp::ParameterValue(2.0));
  node->get_parameter(name + ".reverse_penalty", _search_info.reverse_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".gear_change_penalty", rclcpp::ParameterValue(0.0));
  node->get_parameter(name + ".gear_change_penalty", _gear_change_penalty_m);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".analytic_gear_change_deferrals", rclcpp::ParameterValue(0));
  node->get_parameter(
    name + ".analytic_gear_change_deferrals", _search_info.analytic_gear_change_deferrals);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".change_penalty", rclcpp::ParameterValue(0.0));
  node->get_parameter(name + ".change_penalty", _search_info.change_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".non_straight_penalty", rclcpp::ParameterValue(1.2));
  node->get_parameter(name + ".non_straight_penalty", _search_info.non_straight_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".cost_penalty", rclcpp::ParameterValue(2.0));
  node->get_parameter(name + ".cost_penalty", _search_info.cost_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".retrospective_penalty", rclcpp::ParameterValue(0.015));
  node->get_parameter(name + ".retrospective_penalty", _search_info.retrospective_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".analytic_expansion_ratio", rclcpp::ParameterValue(3.5));
  node->get_parameter(name + ".analytic_expansion_ratio", _search_info.analytic_expansion_ratio);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".analytic_expansion_max_cost", rclcpp::ParameterValue(200.0));
  node->get_parameter(
    name + ".analytic_expansion_max_cost", _search_info.analytic_expansion_max_cost);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".analytic_expansion_max_cost_override", rclcpp::ParameterValue(false));
  node->get_parameter(
    name + ".analytic_expansion_max_cost_override",
    _search_info.analytic_expansion_max_cost_override);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".use_quadratic_cost_penalty", rclcpp::ParameterValue(false));
  node->get_parameter(
    name + ".use_quadratic_cost_penalty", _search_info.use_quadratic_cost_penalty);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".downsample_obstacle_heuristic", rclcpp::ParameterValue(true));
  node->get_parameter(
    name + ".downsample_obstacle_heuristic", _search_info.downsample_obstacle_heuristic);
  // GENERIC. Default false. When true, a valid pose costs the larger of its cell's cost and
  // the inflation layer's curve applied to the clearance of the padded footprint outline, so
  // the cost sees which way the robot faces. Validity is unchanged. The curve's scaling
  // factor and cutoff (inflation radius minus inscribed radius) are read from the planner
  // costmap's inflation layer on every plan. When it is on, analytic_expansion_max_cost
  // compares this cost, so a max cost below 252 counts samples that pass with the outline
  // near a wall, not only those with the pose cell near one. With
  // analytic_expansion_max_cost_override true, a shot over the max cost is still accepted
  // when its length is under 2 * pi * minimum_turning_radius: only longer shots are refused.
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".footprint_clearance_cost", rclcpp::ParameterValue(false));
  node->get_parameter(
    name + ".footprint_clearance_cost", _search_info.footprint_clearance_cost);
  // PROTOTYPE (F1b band cost, default off; replaces footprint_clearance_cost when on)
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".footprint_band_cost", rclcpp::ParameterValue(false));
  node->get_parameter(name + ".footprint_band_cost", _search_info.footprint_band_cost);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".footprint_band_m", rclcpp::ParameterValue(0.06));
  node->get_parameter(name + ".footprint_band_m", _search_info.footprint_band_m);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".footprint_band_weight", rclcpp::ParameterValue(2.0));
  node->get_parameter(name + ".footprint_band_weight", _search_info.footprint_band_weight);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".analytic_expansion_max_length", rclcpp::ParameterValue(3.0));
  node->get_parameter(name + ".analytic_expansion_max_length", _analytic_expansion_max_length_m);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".max_planning_time", rclcpp::ParameterValue(5.0));
  node->get_parameter(name + ".max_planning_time", _max_planning_time);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".lookup_table_size", rclcpp::ParameterValue(20.0));
  node->get_parameter(name + ".lookup_table_size", _lookup_table_size);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".distance_heuristic_cache_dir", rclcpp::ParameterValue(std::string("")));
  node->get_parameter(
    name + ".distance_heuristic_cache_dir", _search_info.distance_heuristic_cache_dir);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".debug_visualizations", rclcpp::ParameterValue(false));
  node->get_parameter(name + ".debug_visualizations", _debug_visualizations);
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".publish_analytic_expansion_trace", rclcpp::ParameterValue(false));
  node->get_parameter(
    name + ".publish_analytic_expansion_trace", _publish_analytic_expansion_trace);

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".motion_model_for_search", rclcpp::ParameterValue(std::string("DUBIN")));
  node->get_parameter(name + ".motion_model_for_search", _motion_model_for_search);
  _motion_model = fromString(_motion_model_for_search);
  if (_motion_model == MotionModel::UNKNOWN) {
    RCLCPP_WARN(
      _logger,
      "Unable to get MotionModel search type. Given '%s', "
      "valid options are MOORE, VON_NEUMANN, DUBIN, REEDS_SHEPP, STATE_LATTICE.",
      _motion_model_for_search.c_str());
  }

  if (_max_on_approach_iterations <= 0) {
    RCLCPP_WARN(
      _logger, "On approach iteration selected as <= 0, "
      "disabling tolerance and on approach iterations.");
    _max_on_approach_iterations = std::numeric_limits<int>::max();
  }

  if (_max_iterations <= 0) {
    RCLCPP_WARN(
      _logger, "maximum iteration selected as <= 0, "
      "disabling maximum iterations.");
    _max_iterations = std::numeric_limits<int>::max();
  }

  if (_minimum_turning_radius_global_coords < _costmap->getResolution() * _downsampling_factor) {
    RCLCPP_WARN(
      _logger, "Min turning radius cannot be less than the search grid cell resolution!");
    _minimum_turning_radius_global_coords = _costmap->getResolution() * _downsampling_factor;
  }

  // convert to grid coordinates
  if (!_downsample_costmap) {
    _downsampling_factor = 1;
  }
  _search_info.minimum_turning_radius =
    _minimum_turning_radius_global_coords / (_costmap->getResolution() * _downsampling_factor);
  _search_info.gear_change_penalty = static_cast<float>(
    _gear_change_penalty_m / (_costmap->getResolution() * _downsampling_factor));
  _search_info.analytic_expansion_max_length = static_cast<float>(
    _analytic_expansion_max_length_m / (_costmap->getResolution() * _downsampling_factor));
  _lookup_table_dim =
    static_cast<float>(_lookup_table_size) /
    static_cast<float>(_costmap->getResolution() * _downsampling_factor);

  // Make sure its a whole number
  _lookup_table_dim = static_cast<float>(static_cast<int>(_lookup_table_dim));

  // Make sure its an odd number
  if (static_cast<int>(_lookup_table_dim) % 2 == 0) {
    RCLCPP_INFO(
      _logger,
      "Even sized heuristic lookup table size set %f, increasing size by 1 to make odd",
      _lookup_table_dim);
    _lookup_table_dim += 1.0;
  }

  // Initialize collision checker
  _collision_checker = GridCollisionChecker(_costmap_ros, _angle_quantizations, node);
  _collision_checker.setFootprint(
    _costmap_ros->getRobotFootprint(),
    _costmap_ros->getUseRadius(),
    findCircumscribedCost(
      _costmap_ros,
      _costmap->getResolution() * (_downsample_costmap ? _downsampling_factor : 1)));

  // Initialize A* template
  _a_star = std::make_unique<AStarAlgorithm<NodeHybrid>>(_motion_model, _search_info);
  _a_star->setLogger(_logger);
  _a_star->initialize(
    _allow_unknown,
    _max_iterations,
    _max_on_approach_iterations,
    _terminal_checking_interval,
    _max_planning_time,
    _lookup_table_dim,
    _angle_quantizations);

  // Initialize path smoother
  SmootherParams params;
  params.get(node, name);
  if (smooth_path) {
    _smoother = std::make_unique<Smoother>(params);
    _smoother->initialize(_minimum_turning_radius_global_coords);
  }

  // Initialize costmap downsampler
  if (_downsample_costmap && _downsampling_factor > 1) {
    _costmap_downsampler = std::make_unique<CostmapDownsampler>();
    std::string topic_name = "downsampled_costmap";
    _costmap_downsampler->on_configure(
      node, _global_frame, topic_name, _costmap, _downsampling_factor);
  }

  _raw_plan_publisher = node->create_publisher<nav_msgs::msg::Path>("unsmoothed_plan", 1);

  if (_debug_visualizations) {
    _expansions_publisher = node->create_publisher<geometry_msgs::msg::PoseArray>("expansions", 1);
    _planned_footprints_publisher = node->create_publisher<visualization_msgs::msg::MarkerArray>(
      "planned_footprints", 1);
    _smoothed_footprints_publisher =
      node->create_publisher<visualization_msgs::msg::MarkerArray>(
      "smoothed_footprints", 1);
  }
  if (_publish_analytic_expansion_trace) {
    _analytic_expansion_trace_publisher =
      node->create_publisher<std_msgs::msg::String>(
      "analytic_expansion_trace", rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
  }

  RCLCPP_INFO(
    _logger, "Configured plugin %s of type SmacPlannerHybrid with "
    "maximum iterations %i, max on approach iterations %i, and %s. Tolerance %.2f."
    "Using motion model: %s.",
    _name.c_str(), _max_iterations, _max_on_approach_iterations,
    _allow_unknown ? "allowing unknown traversal" : "not allowing unknown traversal",
    _tolerance, toString(_motion_model).c_str());
}

void SmacPlannerHybrid::activate()
{
  RCLCPP_INFO(
    _logger, "Activating plugin %s of type SmacPlannerHybrid",
    _name.c_str());
  _raw_plan_publisher->on_activate();
  if (_debug_visualizations) {
    _expansions_publisher->on_activate();
    _planned_footprints_publisher->on_activate();
    _smoothed_footprints_publisher->on_activate();
  }
  if (_publish_analytic_expansion_trace) {
    _analytic_expansion_trace_publisher->on_activate();
  }
  if (_costmap_downsampler) {
    _costmap_downsampler->on_activate();
  }
  auto node = _node.lock();
  // Add callback for dynamic parameters
  _dyn_params_handler = node->add_on_set_parameters_callback(
    std::bind(&SmacPlannerHybrid::dynamicParametersCallback, this, _1));

  // Special case handling to obtain resolution changes in global costmap
  auto resolution_remote_cb = [this](const rclcpp::Parameter & p) {
      auto node = _node.lock();
      dynamicParametersCallback(
        {rclcpp::Parameter("resolution", rclcpp::ParameterValue(p.as_double()))});
    };
  _remote_param_subscriber = std::make_shared<rclcpp::ParameterEventHandler>(_node.lock());
  _remote_resolution_handler = _remote_param_subscriber->add_parameter_callback(
    "resolution", resolution_remote_cb, "global_costmap/global_costmap");
}

void SmacPlannerHybrid::deactivate()
{
  RCLCPP_INFO(
    _logger, "Deactivating plugin %s of type SmacPlannerHybrid",
    _name.c_str());
  _raw_plan_publisher->on_deactivate();
  if (_debug_visualizations) {
    _expansions_publisher->on_deactivate();
    _planned_footprints_publisher->on_deactivate();
    _smoothed_footprints_publisher->on_deactivate();
  }
  if (_publish_analytic_expansion_trace) {
    _analytic_expansion_trace_publisher->on_deactivate();
  }
  if (_costmap_downsampler) {
    _costmap_downsampler->on_deactivate();
  }
}

void SmacPlannerHybrid::cleanup()
{
  RCLCPP_INFO(
    _logger, "Cleaning up plugin %s of type SmacPlannerHybrid",
    _name.c_str());
  auto node = _node.lock();
  if (_dyn_params_handler && node) {
    node->remove_on_set_parameters_callback(_dyn_params_handler.get());
  }
  _dyn_params_handler.reset();
  nav2_smac_planner::NodeHybrid::destroyStaticAssets();
  _a_star.reset();
  _smoother.reset();
  if (_costmap_downsampler) {
    _costmap_downsampler->on_cleanup();
    _costmap_downsampler.reset();
  }
  _downsampled_costmap = nullptr;
  _raw_plan_publisher.reset();
  if (_debug_visualizations) {
    _expansions_publisher.reset();
    _planned_footprints_publisher.reset();
    _smoothed_footprints_publisher.reset();
  }
  _analytic_expansion_trace_publisher.reset();
}

nav_msgs::msg::Path SmacPlannerHybrid::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  std::function<bool()> cancel_checker)
{
  std::lock_guard<std::mutex> lock_reinit(_mutex);
  const bool trace_enabled = _publish_analytic_expansion_trace;
  const uint64_t trace_request_id = trace_enabled ? ++_trace_plan_id : 0;
  std::string trace_result = "exception";
  std::string trace_failure_reason;
  std::vector<std::string> trace_records;
  if (trace_enabled) {
    _a_star->setAnalyticExpansionTraceRequestId(trace_request_id);
    trace_records.emplace_back(
      "{\"schema\":1,\"event\":\"plan_boundary\",\"request_id\":" +
      std::to_string(trace_request_id) + ",\"result\":\"started\"}");
    _a_star->setAnalyticExpansionTraceCallback(
      [&trace_records](const std::string & json_record) {
        trace_records.push_back(json_record);
      });
  }
  ScopeExit flush_trace([&]() {
      if (trace_enabled) {
        _a_star->setAnalyticExpansionTraceCallback({});
      }
      if (!trace_enabled || !_analytic_expansion_trace_publisher ||
      !_analytic_expansion_trace_publisher->is_activated())
      {
        return;
      }
      std::string boundary =
      "{\"schema\":1,\"event\":\"plan_boundary\",\"request_id\":" +
      std::to_string(trace_request_id) + ",\"result\":\"" + trace_result +
      "\",\"analytic_opportunities\":" +
      std::to_string(_a_star->getAnalyticExpansionTraceOpportunities()) +
      ",\"schedule_skips\":" +
      std::to_string(_a_star->getAnalyticExpansionTraceScheduleSkips()) +
      ",\"candidate_attempts\":" +
      std::to_string(_a_star->getAnalyticExpansionTraceAttempts());
      if (!trace_failure_reason.empty()) {
        boundary += ",\"failure_reason\":\"" + trace_failure_reason + "\"";
      }
      trace_records.emplace_back(boundary + "}");
      std::string json_array = "[";
      for (size_t i = 0; i < trace_records.size(); ++i) {
        if (i != 0) {
          json_array += ",";
        }
        json_array += trace_records[i];
      }
      json_array += "]";
      std_msgs::msg::String message;
      message.data = std::move(json_array);
      _analytic_expansion_trace_publisher->publish(message);
    });
  steady_clock::time_point a = steady_clock::now();

  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(_costmap->getMutex()));
  // Reported by the hard-ceiling fatal lines only: the ceiling's clock includes this wait.
  const double lock_wait_ms = duration<double, std::milli>(steady_clock::now() - a).count();

  if (std::abs(_costmap->getResolution() - _configured_resolution) > 1e-5) {
    trace_failure_reason = "costmap_resolution_changed";
    throw nav2_core::PlannerException(
      "SmacPlannerHybrid configuration invariant violation: costmap resolution mutated "
      "post-configure! Configured resolution: " + std::to_string(_configured_resolution) +
      " m/cell; Current resolution: " + std::to_string(_costmap->getResolution()) +
      " m/cell. Motion model primitives and heuristic tables are invalid for this grid.");
  }

  // Downsample costmap, if required
  nav2_costmap_2d::Costmap2D * costmap = _costmap;
  if (_costmap_downsampler) {
    costmap = _costmap_downsampler->downsample(_downsampling_factor);
    _downsampled_costmap = costmap;
    _collision_checker.setCostmap(costmap);
  } else {
    _downsampled_costmap = nullptr;
  }

  // Set collision checker and costmap information
  _collision_checker.setFootprint(
    _costmap_ros->getRobotFootprint(),
    _costmap_ros->getUseRadius(),
    findCircumscribedCost(_costmap_ros, costmap->getResolution()));
  // Outline clearance cost (off by default): refreshes its inputs from the inflation layer
  // and rebuilds the distance field only when the searched costmap's contents changed.
  _collision_checker.setFootprintClearanceCost(_search_info.footprint_clearance_cost);
  _collision_checker.setFootprintBandCost(
    _search_info.footprint_band_cost, _search_info.footprint_band_m,
    _search_info.footprint_band_weight, _search_info.cost_penalty,
    _search_info.use_quadratic_cost_penalty);
  _collision_checker.prepareFootprintClearanceCost(_allow_unknown);
  _a_star->setCollisionChecker(&_collision_checker);

  // Set starting point, in A* bin search coordinates
  float mx_start, my_start, mx_goal, my_goal;
  if (!costmap->worldToMapContinuous(
    start.pose.position.x,
    start.pose.position.y,
    mx_start,
    my_start))
  {
    trace_failure_reason = "start_outside_map";
    throw nav2_core::StartOutsideMapBounds(
            "Start Coordinates of(" + std::to_string(start.pose.position.x) + ", " +
            std::to_string(start.pose.position.y) + ") was outside bounds");
  }

  double orientation_bin = std::round(tf2::getYaw(start.pose.orientation) / _angle_bin_size);
  while (orientation_bin < 0.0) {
    orientation_bin += static_cast<float>(_angle_quantizations);
  }
  // This is needed to handle precision issues
  if (orientation_bin >= static_cast<float>(_angle_quantizations)) {
    orientation_bin -= static_cast<float>(_angle_quantizations);
  }
  _a_star->setStart(mx_start, my_start, static_cast<unsigned int>(orientation_bin));

  // Set goal point, in A* bin search coordinates
  if (!costmap->worldToMapContinuous(
    goal.pose.position.x,
    goal.pose.position.y,
    mx_goal,
    my_goal))
  {
    trace_failure_reason = "goal_outside_map";
    throw nav2_core::GoalOutsideMapBounds(
            "Goal Coordinates of(" + std::to_string(goal.pose.position.x) + ", " +
            std::to_string(goal.pose.position.y) + ") was outside bounds");
  }
  double continuous_bin = tf2::getYaw(goal.pose.orientation) / _angle_bin_size;
  while (continuous_bin < 0.0) {
    continuous_bin += static_cast<double>(_angle_quantizations);
  }
  while (continuous_bin >= static_cast<double>(_angle_quantizations)) {
    continuous_bin -= static_cast<double>(_angle_quantizations);
  }
  orientation_bin = std::round(continuous_bin);
  // This is needed to handle precision issues
  if (orientation_bin >= static_cast<float>(_angle_quantizations)) {
    orientation_bin -= static_cast<float>(_angle_quantizations);
  }
  _a_star->setGoal(
    mx_goal, my_goal, static_cast<unsigned int>(orientation_bin),
    static_cast<float>(continuous_bin));

  // Setup message
  nav_msgs::msg::Path plan;
  plan.header.stamp = _clock->now();
  plan.header.frame_id = _global_frame;
  geometry_msgs::msg::PoseStamped pose;
  pose.header = plan.header;
  pose.pose.position.z = 0.0;
  pose.pose.orientation.x = 0.0;
  pose.pose.orientation.y = 0.0;
  pose.pose.orientation.z = 0.0;
  pose.pose.orientation.w = 1.0;

  // Corner case of start and goal being on the same cell
  if (std::floor(mx_start) == std::floor(mx_goal) &&
    std::floor(my_start) == std::floor(my_goal))
  {
    pose.pose = start.pose;
    pose.pose.orientation = goal.pose.orientation;
    plan.poses.push_back(pose);

    // Publish raw path for debug
    if (_raw_plan_publisher->get_subscription_count() > 0) {
      _raw_plan_publisher->publish(plan);
    }

    trace_result = "succeeded";
    return plan;
  }

  // Compute plan
  NodeHybrid::CoordinateVector path;
  int num_iterations = 0;
  std::string error;
  std::unique_ptr<std::vector<std::tuple<float, float, float>>> expansions = nullptr;
  if (_debug_visualizations) {
    expansions = std::make_unique<std::vector<std::tuple<float, float, float>>>();
  }
  // Note: All exceptions thrown are handled by the planner server and returned to the action
  bool path_found = false;
  const steady_clock::time_point search_start = steady_clock::now();
  // Lock wait plus everything up to here: downsampling, collision checker, start and goal
  // (setGoal recomputes the obstacle heuristic when its cache does not apply).
  const double pre_search_ms = duration<double, std::milli>(search_start - a).count();
  _a_star->setPreSearchTimes(lock_wait_ms, pre_search_ms);
  try {
    path_found = _a_star->createPath(
      path, num_iterations,
      _tolerance / static_cast<float>(costmap->getResolution()), cancel_checker, expansions.get());
  } catch (const nav2_core::GoalOccupied &) {
    trace_result = "failed";
    trace_failure_reason = "goal_occupied";
    throw;
  } catch (const nav2_core::PlannerCancelled &) {
    trace_result = "failed";
    trace_failure_reason = "cancelled";
    throw;
  }
  const steady_clock::time_point search_end = steady_clock::now();
  const double search_ms = duration<double, std::milli>(search_end - search_start).count();
  if (!path_found) {
    if (_debug_visualizations) {
      geometry_msgs::msg::PoseArray msg;
      geometry_msgs::msg::Pose msg_pose;
      msg.header.stamp = _clock->now();
      msg.header.frame_id = _global_frame;
      for (auto & e : *expansions) {
        msg_pose.position.x = std::get<0>(e);
        msg_pose.position.y = std::get<1>(e);
        msg_pose.orientation = getWorldOrientation(std::get<2>(e));
        msg.poses.push_back(msg_pose);
      }
      _expansions_publisher->publish(msg);
    }

    // Note: If the start is blocked only one iteration will occur before failure
    if (num_iterations == 1) {
      trace_result = "failed";
      trace_failure_reason = "start_occupied";
      throw nav2_core::StartOccupied("Start occupied");
    }

    if (num_iterations < _a_star->getMaxIterations()) {
      trace_result = "failed";
      trace_failure_reason = "no_valid_path";
      throw nav2_core::NoValidPathCouldBeFound("no valid path found");
    } else {
      trace_result = "failed";
      trace_failure_reason = "max_iterations";
      throw nav2_core::PlannerTimedOut("exceeded maximum iterations");
    }
  }

  // Convert to world coordinates
  plan.poses.reserve(path.size());
  for (int i = path.size() - 1; i >= 0; --i) {
    pose.pose = getWorldCoords(path[i].x, path[i].y, costmap);
    pose.pose.orientation = getWorldOrientation(path[i].theta);
    plan.poses.push_back(pose);
  }

  // Publish raw path for debug
  if (_raw_plan_publisher->get_subscription_count() > 0) {
    _raw_plan_publisher->publish(plan);
  }

  if (_debug_visualizations) {
    // Publish expansions for debug
    auto now = _clock->now();
    geometry_msgs::msg::PoseArray msg;
    geometry_msgs::msg::Pose msg_pose;
    msg.header.stamp = now;
    msg.header.frame_id = _global_frame;
    for (auto & e : *expansions) {
      msg_pose.position.x = std::get<0>(e);
      msg_pose.position.y = std::get<1>(e);
      msg_pose.orientation = getWorldOrientation(std::get<2>(e));
      msg.poses.push_back(msg_pose);
    }
    _expansions_publisher->publish(msg);

    if (_planned_footprints_publisher->get_subscription_count() > 0) {
      // Clear all markers first
      auto marker_array = std::make_unique<visualization_msgs::msg::MarkerArray>();
      visualization_msgs::msg::Marker clear_all_marker;
      clear_all_marker.action = visualization_msgs::msg::Marker::DELETEALL;
      marker_array->markers.push_back(clear_all_marker);
      _planned_footprints_publisher->publish(std::move(marker_array));

      // Publish smoothed footprints for debug
      marker_array = std::make_unique<visualization_msgs::msg::MarkerArray>();
      for (size_t i = 0; i < plan.poses.size(); i++) {
        const std::vector<geometry_msgs::msg::Point> edge =
          transformFootprintToEdges(plan.poses[i].pose, _costmap_ros->getRobotFootprint());
        marker_array->markers.push_back(createMarker(edge, i, _global_frame, now));
      }
      _planned_footprints_publisher->publish(std::move(marker_array));
    }
  }

  // Find how much time we have left to do smoothing
  steady_clock::time_point b = steady_clock::now();
  duration<double> time_span = duration_cast<duration<double>>(b - a);
  // From the search's return to here: pose conversion, the raw plan and, with
  // debug_visualizations, every expanded node converted and published.
  const double post_search_ms = duration<double, std::milli>(b - search_end).count();
  if (_max_planning_time > 0.0 && time_span.count() >= _max_planning_time) {
    RCLCPP_FATAL(
      _logger,
      "CRITICAL TIMING FAILURE: SmacPlannerHybrid search exceeded hard planning ceiling of "
      "%.1f ms (took %.1f ms)! Costmap lock wait: %.1f ms, Pre-search setup: %.1f ms, "
      "Search: %.1f ms, Post-search (path conversion and debug publishing): %.1f ms, "
      "Total: %.1f ms, Iterations: %i, Best heuristic dist: %s, Queue size: %zu, "
      "Path found: yes (%zu poses). "
      "Hard terminating planner to prevent inoperable navigation.",
      _max_planning_time * 1000.0, time_span.count() * 1000.0,
      lock_wait_ms, pre_search_ms - lock_wait_ms, search_ms, post_search_ms,
      time_span.count() * 1000.0, num_iterations,
      fatalLogHeuristicDistance(_a_star->getBestHeuristicDistance()).c_str(),
      _a_star->getQueueSize(), plan.poses.size());
    std::abort();
  }
  double time_remaining = _max_planning_time - static_cast<double>(time_span.count());

  // PROTOTYPE instrumentation (F1b screen): one line per found plan
  RCLCPP_INFO(
    _logger,
    "F1B_PROTO start=(%.3f,%.3f) goal=(%.3f,%.3f) iterations=%d band_on=%d "
    "band_evals=%llu band_hits=%llu search_ms=%.2f",
    start.pose.position.x, start.pose.position.y, goal.pose.position.x, goal.pose.position.y,
    num_iterations, _collision_checker.footprintBandCostActive() ? 1 : 0,
    _collision_checker.getBandEvaluations(), _collision_checker.getBandHits(), search_ms);

#ifdef BENCHMARK_TESTING
  std::cout << "It took " << time_span.count() * 1000 <<
    " milliseconds with " << num_iterations << " iterations." << std::endl;
#endif

  // Smooth plan
  if (_smoother && num_iterations > 1) {
    _smoother->smooth(plan, costmap, time_remaining);
  }

  steady_clock::time_point end_planning = steady_clock::now();
  duration<double> total_time_span = duration_cast<duration<double>>(end_planning - a);
  if (_max_planning_time > 0.0 && total_time_span.count() >= _max_planning_time) {
    RCLCPP_FATAL(
      _logger,
      "CRITICAL TIMING FAILURE: SmacPlannerHybrid total planning exceeded hard ceiling of "
      "%.1f ms (took %.1f ms)! Costmap lock wait: %.1f ms, Pre-search setup: %.1f ms, "
      "Search: %.1f ms, Post-search (path conversion and debug publishing): %.1f ms, "
      "Smoothing: %.1f ms, Total: %.1f ms, Iterations: %i, Best heuristic dist: %s, "
      "Queue size: %zu, Path found: yes (%zu poses). "
      "Hard terminating planner to prevent inoperable navigation.",
      _max_planning_time * 1000.0, total_time_span.count() * 1000.0,
      lock_wait_ms, pre_search_ms - lock_wait_ms, search_ms, post_search_ms,
      duration<double, std::milli>(end_planning - b).count(),
      total_time_span.count() * 1000.0, num_iterations,
      fatalLogHeuristicDistance(_a_star->getBestHeuristicDistance()).c_str(),
      _a_star->getQueueSize(), plan.poses.size());
    std::abort();
  }

#ifdef BENCHMARK_TESTING
  steady_clock::time_point c = steady_clock::now();
  duration<double> time_span2 = duration_cast<duration<double>>(c - b);
  std::cout << "It took " << time_span2.count() * 1000 <<
    " milliseconds to smooth path." << std::endl;
#endif

  if (_debug_visualizations) {
    if (_smoothed_footprints_publisher->get_subscription_count() > 0) {
      // Clear all markers first
      auto marker_array = std::make_unique<visualization_msgs::msg::MarkerArray>();
      visualization_msgs::msg::Marker clear_all_marker;
      clear_all_marker.action = visualization_msgs::msg::Marker::DELETEALL;
      marker_array->markers.push_back(clear_all_marker);
      _smoothed_footprints_publisher->publish(std::move(marker_array));

      // Publish smoothed footprints for debug
      marker_array = std::make_unique<visualization_msgs::msg::MarkerArray>();
      auto now = _clock->now();
      for (size_t i = 0; i < plan.poses.size(); i++) {
        const std::vector<geometry_msgs::msg::Point> edge =
          transformFootprintToEdges(plan.poses[i].pose, _costmap_ros->getRobotFootprint());
        marker_array->markers.push_back(createMarker(edge, i, _global_frame, now));
      }
      _smoothed_footprints_publisher->publish(std::move(marker_array));
    }
  }

  trace_result = "succeeded";
  return plan;
}

rcl_interfaces::msg::SetParametersResult
SmacPlannerHybrid::dynamicParametersCallback(std::vector<rclcpp::Parameter> parameters)
{
  rcl_interfaces::msg::SetParametersResult result;
  std::lock_guard<std::mutex> lock_reinit(_mutex);

  const auto trace_parameter = std::find_if(
    parameters.begin(), parameters.end(), [this](const rclcpp::Parameter & parameter) {
      return parameter.get_name() == _name + ".publish_analytic_expansion_trace";
    });
  if (trace_parameter != parameters.end()) {
    result.successful = false;
    result.reason = "publish_analytic_expansion_trace is configure-time only; "
      "reconfigure the planner to change it";
    return result;
  }

  const auto cache_dir_parameter = std::find_if(
    parameters.begin(), parameters.end(), [this](const rclcpp::Parameter & parameter) {
      return parameter.get_name() == _name + ".distance_heuristic_cache_dir";
    });
  if (cache_dir_parameter != parameters.end()) {
    result.successful = false;
    result.reason = "distance_heuristic_cache_dir is configure-time only; "
      "reconfigure the planner to change it";
    return result;
  }

  // Validate candidate A* geometry before mutating live planner state or replacing _a_star.
  {
    bool cand_downsample = _downsample_costmap;
    int cand_downsampling_factor = _downsampling_factor;
    double cand_lookup_table_size = _lookup_table_size;
    float cand_min_turning_radius = _minimum_turning_radius_global_coords;
    unsigned int cand_angle_quantizations = _angle_quantizations;
    MotionModel cand_motion_model = _motion_model;
    bool affects_lookup = false;

    for (const auto & parameter : parameters) {
      const auto & type = parameter.get_type();
      const auto & name = parameter.get_name();
      if (type == ParameterType::PARAMETER_DOUBLE) {
        if (name == _name + ".lookup_table_size") {
          cand_lookup_table_size = parameter.as_double();
          affects_lookup = true;
        } else if (name == _name + ".minimum_turning_radius") {
          cand_min_turning_radius = static_cast<float>(parameter.as_double());
          affects_lookup = true;
        } else if (name == "resolution") {
          affects_lookup = true;
        }
      } else if (type == ParameterType::PARAMETER_BOOL) {
        if (name == _name + ".downsample_costmap") {
          cand_downsample = parameter.as_bool();
          affects_lookup = true;
        }
      } else if (type == ParameterType::PARAMETER_INTEGER) {
        if (name == _name + ".downsampling_factor") {
          if (parameter.as_int() <= 0) {
            result.successful = false;
            result.reason = "downsampling_factor must be positive";
            return result;
          }
          cand_downsampling_factor = static_cast<int>(parameter.as_int());
          affects_lookup = true;
        } else if (name == _name + ".angle_quantization_bins") {
          if (parameter.as_int() <= 0) {
            result.successful = false;
            result.reason = "angle_quantization_bins must be positive";
            return result;
          }
          cand_angle_quantizations = static_cast<unsigned int>(parameter.as_int());
          affects_lookup = true;
        }
      } else if (type == ParameterType::PARAMETER_STRING) {
        if (name == _name + ".motion_model_for_search") {
          cand_motion_model = fromString(parameter.as_string());
          affects_lookup = true;
        }
      }
    }

    if (affects_lookup) {
      const int eff_factor = cand_downsample ? cand_downsampling_factor : 1;
      const double eff_res = _costmap->getResolution() * eff_factor;
      if (!std::isfinite(cand_lookup_table_size) || cand_lookup_table_size < 0.0 ||
        !std::isfinite(eff_res) || eff_res <= 0.0)
      {
        result.successful = false;
        result.reason = "lookup_table_size must be finite and non-negative";
        return result;
      }
      float cand_dim = static_cast<float>(cand_lookup_table_size) / static_cast<float>(eff_res);
      if (!std::isfinite(cand_dim) || cand_dim > 16777214.0f) {
        result.successful = false;
        result.reason = "lookup_table_size overflows distance heuristic table bounds";
        return result;
      }
      cand_dim = static_cast<float>(static_cast<int>(cand_dim));
      if (static_cast<int>(cand_dim) % 2 == 0) {
        cand_dim += 1.0f;
      }
      const float cand_radius_cells = static_cast<float>(cand_min_turning_radius / eff_res);
      const DistanceHeuristicCacheKey cand_key{
        cand_dim, cand_motion_model, cand_angle_quantizations, cand_radius_cells};
      if (distanceHeuristicExpectedEntryCount(cand_key) == 0u) {
        result.successful = false;
        result.reason = "invalid distance heuristic lookup table parameters";
        return result;
      }
    }
  }

  bool reinit_collision_checker = false;
  bool reinit_a_star = false;
  bool reinit_downsampler = false;
  bool reinit_smoother = false;

  for (auto parameter : parameters) {
    const auto & type = parameter.get_type();
    const auto & name = parameter.get_name();

    if (type == ParameterType::PARAMETER_DOUBLE) {
      if (name == _name + ".max_planning_time") {
        reinit_a_star = true;
        _max_planning_time = parameter.as_double();
      } else if (name == _name + ".tolerance") {
        _tolerance = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".lookup_table_size") {
        reinit_a_star = true;
        _lookup_table_size = parameter.as_double();
      } else if (name == _name + ".minimum_turning_radius") {
        reinit_a_star = true;
        if (_smoother) {
          reinit_smoother = true;
        }

        if (parameter.as_double() < _costmap->getResolution() * _downsampling_factor) {
          RCLCPP_ERROR(
            _logger, "Min turning radius cannot be less than the search grid cell resolution!");
          result.successful = false;
        }

        _minimum_turning_radius_global_coords = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".reverse_penalty") {
        reinit_a_star = true;
        _search_info.reverse_penalty = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".gear_change_penalty") {
        reinit_a_star = true;
        _gear_change_penalty_m = parameter.as_double();
      } else if (name == _name + ".change_penalty") {
        reinit_a_star = true;
        _search_info.change_penalty = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".non_straight_penalty") {
        reinit_a_star = true;
        _search_info.non_straight_penalty = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".cost_penalty") {
        reinit_a_star = true;
        _search_info.cost_penalty = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".footprint_band_m") {
        _search_info.footprint_band_m = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".footprint_band_weight") {
        _search_info.footprint_band_weight = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".retrospective_penalty") {
        reinit_a_star = true;
        _search_info.retrospective_penalty = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".analytic_expansion_ratio") {
        reinit_a_star = true;
        _search_info.analytic_expansion_ratio = static_cast<float>(parameter.as_double());
      } else if (name == _name + ".analytic_expansion_max_length") {
        reinit_a_star = true;
        _analytic_expansion_max_length_m = parameter.as_double();
      } else if (name == _name + ".analytic_expansion_max_cost") {
        reinit_a_star = true;
        _search_info.analytic_expansion_max_cost = static_cast<float>(parameter.as_double());
      } else if (name == "resolution") {
        // Special case: When the costmap's resolution changes, need to reinitialize
        // the controller to have new resolution information
        RCLCPP_INFO(_logger, "Costmap resolution changed. Reinitializing SmacPlannerHybrid.");
        reinit_collision_checker = true;
        reinit_a_star = true;
        reinit_downsampler = true;
        reinit_smoother = true;
      }
    } else if (type == ParameterType::PARAMETER_BOOL) {
      if (name == _name + ".downsample_costmap") {
        reinit_downsampler = true;
        reinit_a_star = true;
        _downsample_costmap = parameter.as_bool();
      } else if (name == _name + ".allow_unknown") {
        reinit_a_star = true;
        _allow_unknown = parameter.as_bool();
      } else if (name == _name + ".cache_obstacle_heuristic") {
        reinit_a_star = true;
        _search_info.cache_obstacle_heuristic = parameter.as_bool();
      } else if (name == _name + ".allow_primitive_interpolation") {
        _search_info.allow_primitive_interpolation = parameter.as_bool();
        reinit_a_star = true;
      } else if (name == _name + ".smooth_path") {
        if (parameter.as_bool()) {
          reinit_smoother = true;
        } else {
          _smoother.reset();
        }
      } else if (name == _name + ".analytic_expansion_max_cost_override") {
        _search_info.analytic_expansion_max_cost_override = parameter.as_bool();
        reinit_a_star = true;
      } else if (name == _name + ".use_quadratic_cost_penalty") {
        _search_info.use_quadratic_cost_penalty = parameter.as_bool();
        reinit_a_star = true;
      } else if (name == _name + ".footprint_clearance_cost") {
        // Applied to the collision checker at the start of every plan; A* does not read it,
        // so no re-initialisation is needed
        _search_info.footprint_clearance_cost = parameter.as_bool();
      } else if (name == _name + ".footprint_band_cost") {
        _search_info.footprint_band_cost = parameter.as_bool();
      }
    } else if (type == ParameterType::PARAMETER_INTEGER) {
      if (name == _name + ".downsampling_factor") {
        reinit_a_star = true;
        reinit_downsampler = true;
        _downsampling_factor = parameter.as_int();
      } else if (name == _name + ".analytic_gear_change_deferrals") {
        reinit_a_star = true;
        _search_info.analytic_gear_change_deferrals = static_cast<int>(parameter.as_int());
      } else if (name == _name + ".max_iterations") {
        reinit_a_star = true;
        _max_iterations = parameter.as_int();
        if (_max_iterations <= 0) {
          RCLCPP_INFO(
            _logger, "maximum iteration selected as <= 0, "
            "disabling maximum iterations.");
          _max_iterations = std::numeric_limits<int>::max();
        }
      } else if (name == _name + ".max_on_approach_iterations") {
        reinit_a_star = true;
        _max_on_approach_iterations = parameter.as_int();
        if (_max_on_approach_iterations <= 0) {
          RCLCPP_INFO(
            _logger, "On approach iteration selected as <= 0, "
            "disabling tolerance and on approach iterations.");
          _max_on_approach_iterations = std::numeric_limits<int>::max();
        }
      } else if (name == _name + ".terminal_checking_interval") {
        reinit_a_star = true;
        _terminal_checking_interval = parameter.as_int();
      } else if (name == _name + ".angle_quantization_bins") {
        reinit_collision_checker = true;
        reinit_a_star = true;
        int angle_quantizations = parameter.as_int();
        _angle_bin_size = 2.0 * M_PI / angle_quantizations;
        _angle_quantizations = static_cast<unsigned int>(angle_quantizations);
      }
    } else if (type == ParameterType::PARAMETER_STRING) {
      if (name == _name + ".motion_model_for_search") {
        reinit_a_star = true;
        _motion_model = fromString(parameter.as_string());
        if (_motion_model == MotionModel::UNKNOWN) {
          RCLCPP_WARN(
            _logger,
            "Unable to get MotionModel search type. Given '%s', "
            "valid options are MOORE, VON_NEUMANN, DUBIN, REEDS_SHEPP.",
            _motion_model_for_search.c_str());
        }
      }
    }
  }

  // Re-init if needed with mutex lock (to avoid re-init while creating a plan)
  if (reinit_a_star || reinit_downsampler || reinit_collision_checker || reinit_smoother) {
    // convert to grid coordinates
    if (!_downsample_costmap) {
      _downsampling_factor = 1;
    }
    _search_info.minimum_turning_radius =
      _minimum_turning_radius_global_coords / (_costmap->getResolution() * _downsampling_factor);
    _search_info.gear_change_penalty = static_cast<float>(
      _gear_change_penalty_m / (_costmap->getResolution() * _downsampling_factor));
    _search_info.analytic_expansion_max_length = static_cast<float>(
      _analytic_expansion_max_length_m / (_costmap->getResolution() * _downsampling_factor));
    _lookup_table_dim =
      static_cast<float>(_lookup_table_size) /
      static_cast<float>(_costmap->getResolution() * _downsampling_factor);

    // Make sure its a whole number
    _lookup_table_dim = static_cast<float>(static_cast<int>(_lookup_table_dim));

    // Make sure its an odd number
    if (static_cast<int>(_lookup_table_dim) % 2 == 0) {
      RCLCPP_INFO(
        _logger,
        "Even sized heuristic lookup table size set %f, increasing size by 1 to make odd",
        _lookup_table_dim);
      _lookup_table_dim += 1.0;
    }

    auto node = _node.lock();

    // Re-Initialize A* template into a local instance before publishing.
    if (reinit_a_star) {
      auto new_a_star = std::make_unique<AStarAlgorithm<NodeHybrid>>(_motion_model, _search_info);
      new_a_star->setLogger(_logger);
      new_a_star->initialize(
        _allow_unknown,
        _max_iterations,
        _max_on_approach_iterations,
        _terminal_checking_interval,
        _max_planning_time,
        _lookup_table_dim,
        _angle_quantizations);
      _a_star = std::move(new_a_star);
    }

    // Re-Initialize costmap downsampler
    if (reinit_downsampler) {
      if (_costmap_downsampler) {
        if ((_downsampled_costmap != nullptr &&
          NodeHybrid::obstacle_heuristic_costmap == _downsampled_costmap) ||
          (_collision_checker.getCostmap() != _costmap &&
          NodeHybrid::obstacle_heuristic_costmap == _collision_checker.getCostmap()))
        {
          NodeHybrid::obstacle_heuristic_costmap = nullptr;
        }
        _costmap_downsampler->on_cleanup();
        _costmap_downsampler.reset();
        _downsampled_costmap = nullptr;
      }
      _collision_checker.setCostmap(_costmap);
      if (_downsample_costmap && _downsampling_factor > 1) {
        std::string topic_name = "downsampled_costmap";
        _costmap_downsampler = std::make_unique<CostmapDownsampler>();
        _costmap_downsampler->on_configure(
          node, _global_frame, topic_name, _costmap, _downsampling_factor);
        if (_raw_plan_publisher && _raw_plan_publisher->is_activated()) {
          _costmap_downsampler->on_activate();
        }
      }
    }

    // Re-Initialize collision checker
    if (reinit_collision_checker) {
      _collision_checker = GridCollisionChecker(_costmap_ros, _angle_quantizations, node);
      _collision_checker.setFootprint(
        _costmap_ros->getRobotFootprint(),
        _costmap_ros->getUseRadius(),
        findCircumscribedCost(
          _costmap_ros,
          _costmap->getResolution() * (_downsample_costmap ? _downsampling_factor : 1)));
    }

    // Re-Initialize smoother
    if (reinit_smoother) {
      SmootherParams params;
      params.get(node, _name);
      _smoother = std::make_unique<Smoother>(params);
      _smoother->initialize(_minimum_turning_radius_global_coords);
    }

    _configured_resolution = _costmap->getResolution();
    _configured_size_x = _costmap->getSizeInCellsX();
    _configured_size_y = _costmap->getSizeInCellsY();
  }
  result.successful = true;
  return result;
}

}  // namespace nav2_smac_planner

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(nav2_smac_planner::SmacPlannerHybrid, nav2_core::GlobalPlanner)
