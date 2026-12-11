// Copyright (c) 2020, Samsung Research America
// Copyright (c) 2020, Applied Electric Vehicles Pty Ltd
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

#include <omp.h>
#include <cmath>
#include <stdexcept>
#include <memory>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <chrono>
#include <thread>
#include <utility>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <array>
#include <cinttypes>
#include <cstring>
#include <cerrno>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/socket.h>
#endif

#include "rclcpp/rclcpp.hpp"
#include "nav2_smac_planner/a_star.hpp"
#include "nav2_smac_planner/fatal_log_format.hpp"
using namespace std::chrono;  // NOLINT

namespace nav2_smac_planner
{
namespace
{
// Opt-in experiment instrumentation. Checkpoints go directly to stderr and are
// flushed before the existing hard abort, independent of ROS topic delivery.
template<typename Queue>
class SearchTiming
{
public:
  using Clock = std::chrono::steady_clock;
  using Point = Clock::time_point;
  bool enabled;
  std::array<double, 4> phase_ms{};
  std::array<uint64_t, 4> phase_samples{};
  Point begin;
  double budget;
  int last_checkpoint = 0;
  uint64_t pops = 0;
  uint64_t sampled_pops = 0;
  uint64_t sampled_expansions = 0;
  uint64_t dropped_records = 0;
  bool sampling = false;
  const int & iterations;
  const Queue & queue;
  const char * outcome = "exception";
  int sink = -1;
  bool sink_is_socket = false;

  SearchTiming(Point start, double budget_s, const int & count, const Queue & open)
  : enabled(isEnabled()), begin(start), budget(budget_s * 1000.0),
    iterations(count), queue(open)
  {
#ifdef __linux__
    if (enabled) {
      // Snapshot the descriptor so later stderr redirection cannot change its type.
      const int original = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 0);
      struct stat status{};
      if (original < 0) {
        return;
      }
      if (fstat(original, &status) != 0) {
        ::close(original);
        return;
      }
      sink_is_socket = S_ISSOCK(status.st_mode);
      if (sink_is_socket || S_ISREG(status.st_mode)) {
        // Socket send flags bound backpressure; files must preserve the shared offset.
        // Regular-file filesystem latency remains unbounded.
        sink = original;
      } else {
        // Reopen independently: dup()+F_SETFL would change shared stderr flags.
        char descriptor_path[64];
        std::snprintf(descriptor_path, sizeof(descriptor_path), "/proc/self/fd/%d", original);
        sink = ::open(descriptor_path, O_WRONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
        if (sink < 0) {
          const int flags = fcntl(original, F_GETFL);
          // Without /proc, dup is safe only if the existing stream is nonblocking.
          if (flags >= 0 && (flags & O_NONBLOCK) != 0) {
            sink = original;
            return;
          }
        }
        ::close(original);
      }
    }
#endif
  }

  static bool isEnabled()
  {
#ifdef __linux__
    const char * value = std::getenv("NAV2_SMAC_TIMING");
    return value != nullptr && std::strcmp(value, "1") == 0;
#else
    return false;
#endif
  }

  void sample_iteration()
  {
    ++pops;
    sampling = (pops % 64 == 1);
    if (sampling) {
      ++sampled_pops;
    }
  }

  Point tick() const {return sampling ? Clock::now() : Point{};}

  void add(size_t phase, Point start)
  {
    if (sampling) {
      phase_ms[phase] += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      ++phase_samples[phase];
    }
  }

  bool writeRecord(const char * data, size_t size)
  {
#ifdef __linux__
    if (sink < 0) {
      return false;
    }
    if (sink_is_socket) {
      const ssize_t written = ::send(sink, data, size, MSG_DONTWAIT | MSG_NOSIGNAL);
      return written >= 0 && static_cast<size_t>(written) == size;
    }
    // A disappearing reader must not turn a diagnostic write into SIGPIPE.
    sigset_t blocked, previous, pending;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &blocked, &previous) != 0) {
      return false;
    }
    if (sigpending(&pending) != 0) {
      pthread_sigmask(SIG_SETMASK, &previous, nullptr);
      return false;
    }
    const bool already_pending = sigismember(&pending, SIGPIPE) == 1;
    const ssize_t written = ::write(sink, data, size);
    const int error = errno;
    if (written < 0 && error == EPIPE && !already_pending) {
      timespec zero{};
      // Drain only the signal from this write, preserving any earlier SIGPIPE.
      while (sigtimedwait(&blocked, nullptr, &zero) < 0 && errno == EINTR) {}
    }
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    return written >= 0 && static_cast<size_t>(written) == size;
#else
    (void)data;
    (void)size;
    return false;
#endif
  }

  void emit(const char * event, size_t queue_size)
  {
    if (!enabled) {
      return;
    }
    char cpu_value[32] = "null";
#if defined(CLOCK_THREAD_CPUTIME_ID)
    timespec cpu{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu) == 0) {
      const int64_t cpu_ns = static_cast<int64_t>(cpu.tv_sec) * INT64_C(1000000000) + cpu.tv_nsec;
      std::snprintf(cpu_value, sizeof(cpu_value), "%" PRId64, cpu_ns);
    }
#endif
    const auto now = Clock::now();
    const int64_t steady_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    const double elapsed = std::chrono::duration<double, std::milli>(now - begin).count();
    char record[1536];  // Below Linux PIPE_BUF: no partial writes on a nonblocking pipe.
    const int length = std::snprintf(
      record, sizeof(record),
      "SMAC_TIMING {\"event\":\"%s\",\"steady_ns\":%" PRId64 ",\"thread_cpu_ns\":%s,"
      "\"elapsed_ms\":%.6f,\"budget_ms\":%.3f,\"iterations\":%d,\"queue\":%zu,"
      "\"pops\":%" PRIu64 ",\"phase_sampling_stride\":64,\"sampled_pops\":%" PRIu64 ","
      "\"sampled_expansions\":%" PRIu64 ",\"dropped_records\":%" PRIu64 ","
      "\"phase_samples\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],"
      "\"phase_times_are_sampled\":true,\"selection_ms\":%.6f,\"analytic_ms\":%.6f,"
      "\"neighbors_ms\":%.6f,\"heuristic_queue_ms\":%.6f}\n",
      event, steady_ns, cpu_value, elapsed, budget, iterations, queue_size,
      pops, sampled_pops, sampled_expansions, dropped_records,
      phase_samples[0], phase_samples[1], phase_samples[2], phase_samples[3],
      phase_ms[0], phase_ms[1], phase_ms[2], phase_ms[3]);
    if (length < 0 || static_cast<size_t>(length) >= sizeof(record) ||
      !writeRecord(record, static_cast<size_t>(length)))
    {
      ++dropped_records;
    }
  }

  ~SearchTiming()
  {
    emit(outcome, queue.size());
#ifdef __linux__
    if (sink >= 0) {
      ::close(sink);
    }
#endif
  }
};

nav2_costmap_2d::Costmap2D * g_obstacle_heuristic_costmap = nullptr;
unsigned int g_obstacle_heuristic_size_x = 0u;
unsigned int g_obstacle_heuristic_size_y = 0u;
float g_obstacle_heuristic_goal_x = std::numeric_limits<float>::quiet_NaN();
float g_obstacle_heuristic_goal_y = std::numeric_limits<float>::quiet_NaN();
bool g_obstacle_heuristic_downsampled = false;
float g_obstacle_heuristic_cost_penalty = std::numeric_limits<float>::quiet_NaN();
bool g_obstacle_heuristic_quadratic = false;
}  // namespace


template<typename NodeT>
AStarAlgorithm<NodeT>::AStarAlgorithm(
  const MotionModel & motion_model,
  const SearchInfo & search_info)
: _traverse_unknown(true),
  _is_initialized(false),
  _max_iterations(0),
  _terminal_checking_interval(5000),
  _max_planning_time(0),
  _x_size(0),
  _y_size(0),
  _search_info(search_info),
  _goal_coordinates(Coordinates()),
  _start(nullptr),
  _goal(nullptr),
  _motion_model(motion_model)
{
  _graph.reserve(100000);
}

template<typename NodeT>
AStarAlgorithm<NodeT>::~AStarAlgorithm()
{
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::initialize(
  const bool & allow_unknown,
  int & max_iterations,
  const int & max_on_approach_iterations,
  const int & terminal_checking_interval,
  const double & max_planning_time,
  const float & lookup_table_size,
  const unsigned int & dim_3_size)
{
  _traverse_unknown = allow_unknown;
  _max_iterations = max_iterations;
  _max_on_approach_iterations = max_on_approach_iterations;
  _terminal_checking_interval = terminal_checking_interval;
  _max_planning_time = max_planning_time;
  _lookup_table_size = lookup_table_size;
  if (!_is_initialized) {
    NodeT::precomputeDistanceHeuristic(lookup_table_size, _motion_model, dim_3_size, _search_info);
  }
  _is_initialized = true;
  _dim3_size = dim_3_size;
  _expander = std::make_unique<AnalyticExpansion<NodeT>>(
    _motion_model, _search_info, _traverse_unknown, _dim3_size);
}

template<>
void AStarAlgorithm<Node2D>::initialize(
  const bool & allow_unknown,
  int & max_iterations,
  const int & max_on_approach_iterations,
  const int & terminal_checking_interval,
  const double & max_planning_time,
  const float & /*lookup_table_size*/,
  const unsigned int & dim_3_size)
{
  _traverse_unknown = allow_unknown;
  _max_iterations = max_iterations;
  _max_on_approach_iterations = max_on_approach_iterations;
  _terminal_checking_interval = terminal_checking_interval;
  _max_planning_time = max_planning_time;

  if (dim_3_size != 1) {
    throw std::runtime_error("Node type Node2D cannot be given non-1 dim 3 quantization.");
  }
  _dim3_size = dim_3_size;
  _expander = std::make_unique<AnalyticExpansion<Node2D>>(
    _motion_model, _search_info, _traverse_unknown, _dim3_size);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::setCollisionChecker(GridCollisionChecker * collision_checker)
{
  _collision_checker = collision_checker;
  _costmap = collision_checker->getCostmap();
  unsigned int x_size = _costmap->getSizeInCellsX();
  unsigned int y_size = _costmap->getSizeInCellsY();

  clearGraph();

  _x_size = x_size;
  _y_size = y_size;
  if constexpr (std::is_same_v<NodeT, NodeHybrid>) {
    if (_is_initialized && _lookup_table_size > 0.0f) {
      NodeT::precomputeDistanceHeuristic(
        _lookup_table_size, _motion_model, _dim3_size, _search_info, false);
    }
  }
  NodeT::initMotionModel(_motion_model, _x_size, _y_size, _dim3_size, _search_info);
  _expander->setCollisionChecker(_collision_checker);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::setAnalyticExpansionTraceCallback(
  const typename AnalyticExpansion<NodeT>::TraceCallback & callback)
{
  _expander->setTraceCallback(callback);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::setAnalyticExpansionTraceRequestId(uint64_t request_id)
{
  _expander->setTraceRequestId(request_id);
}

template<typename NodeT>
uint64_t AStarAlgorithm<NodeT>::getAnalyticExpansionTraceOpportunities() const
{
  return _expander->getTraceOpportunities();
}

template<typename NodeT>
uint64_t AStarAlgorithm<NodeT>::getAnalyticExpansionTraceScheduleSkips() const
{
  return _expander->getTraceScheduleSkips();
}

template<typename NodeT>
uint64_t AStarAlgorithm<NodeT>::getAnalyticExpansionTraceAttempts() const
{
  return _expander->getTraceRequestAttempts();
}

template<typename NodeT>
typename AStarAlgorithm<NodeT>::NodePtr AStarAlgorithm<NodeT>::addToGraph(
  const uint64_t & index)
{
  auto iter = _graph.find(index);
  if (iter != _graph.end()) {
    return &(iter->second);
  }

  return &(_graph.emplace(index, NodeT(index)).first->second);
}

template<>
void AStarAlgorithm<Node2D>::setStart(
  const float & mx,
  const float & my,
  const unsigned int & dim_3)
{
  if (dim_3 != 0) {
    throw std::runtime_error("Node type Node2D cannot be given non-zero starting dim 3.");
  }
  _start = addToGraph(
    Node2D::getIndex(
      static_cast<unsigned int>(mx),
      static_cast<unsigned int>(my),
      getSizeX()));
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::setStart(
  const float & mx,
  const float & my,
  const unsigned int & dim_3)
{
  _start = addToGraph(
    NodeT::getIndex(
      static_cast<unsigned int>(mx),
      static_cast<unsigned int>(my),
      dim_3));
  _start->setPose(Coordinates(mx, my, dim_3));
}

template<>
void AStarAlgorithm<Node2D>::populateExpansionsLog(
  const NodePtr & node,
  std::vector<std::tuple<float, float, float>> * expansions_log)
{
  Node2D::Coordinates coords = node->getCoords(node->getIndex());
  expansions_log->emplace_back(
    _costmap->getOriginX() + ((coords.x + 0.5) * _costmap->getResolution()),
    _costmap->getOriginY() + ((coords.y + 0.5) * _costmap->getResolution()),
    0.0);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::populateExpansionsLog(
  const NodePtr & node,
  std::vector<std::tuple<float, float, float>> * expansions_log)
{
  typename NodeT::Coordinates coords = node->pose;
  expansions_log->emplace_back(
    _costmap->getOriginX() + ((coords.x + 0.5) * _costmap->getResolution()),
    _costmap->getOriginY() + ((coords.y + 0.5) * _costmap->getResolution()),
    NodeT::motion_table.getAngleFromBin(coords.theta));
}

template<>
void AStarAlgorithm<Node2D>::setGoal(
  const float & mx,
  const float & my,
  const unsigned int & dim_3,
  const float & /*continuous_dim_3*/)
{
  if (dim_3 != 0) {
    throw std::runtime_error("Node type Node2D cannot be given non-zero goal dim 3.");
  }

  _goal = addToGraph(
    Node2D::getIndex(
      static_cast<unsigned int>(mx),
      static_cast<unsigned int>(my),
      getSizeX()));
  _goal_coordinates = Node2D::Coordinates(mx, my);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::setGoal(
  const float & mx,
  const float & my,
  const unsigned int & dim_3,
  const float & continuous_dim_3)
{
  _goal = addToGraph(
    NodeT::getIndex(
      static_cast<unsigned int>(mx),
      static_cast<unsigned int>(my),
      dim_3));

  const float angle_bin = (continuous_dim_3 >= 0.0f) ?
    continuous_dim_3 : static_cast<float>(dim_3);
  typename NodeT::Coordinates goal_coords(mx, my, angle_bin);

  const unsigned int size_x = _costmap->getSizeInCellsX();
  const unsigned int size_y = _costmap->getSizeInCellsY();
  if (!_search_info.cache_obstacle_heuristic || goal_coords != _goal_coordinates ||
    _last_heuristic_costmap != _costmap ||
    NodeHybrid::obstacle_heuristic_costmap != _costmap ||
    g_obstacle_heuristic_costmap != _costmap ||
    g_obstacle_heuristic_size_x != size_x ||
    g_obstacle_heuristic_size_y != size_y ||
    g_obstacle_heuristic_goal_x != mx ||
    g_obstacle_heuristic_goal_y != my ||
    g_obstacle_heuristic_downsampled != _search_info.downsample_obstacle_heuristic ||
    g_obstacle_heuristic_cost_penalty != _search_info.cost_penalty ||
    g_obstacle_heuristic_quadratic != NodeHybrid::motion_table.use_quadratic_cost_penalty ||
    _last_heuristic_size_x != size_x || _last_heuristic_size_y != size_y)
  {
    if (!_start) {
      throw std::runtime_error("Start must be set before goal.");
    }

    NodeT::resetObstacleHeuristic(
      _collision_checker->getCostmapROS(), _start->pose.x, _start->pose.y, mx, my, _costmap);
    _last_heuristic_costmap = _costmap;
    _last_heuristic_size_x = size_x;
    _last_heuristic_size_y = size_y;
    g_obstacle_heuristic_costmap = _costmap;
    g_obstacle_heuristic_size_x = size_x;
    g_obstacle_heuristic_size_y = size_y;
    g_obstacle_heuristic_goal_x = mx;
    g_obstacle_heuristic_goal_y = my;
    g_obstacle_heuristic_downsampled = _search_info.downsample_obstacle_heuristic;
    g_obstacle_heuristic_cost_penalty = _search_info.cost_penalty;
    g_obstacle_heuristic_quadratic = NodeHybrid::motion_table.use_quadratic_cost_penalty;
  }

  _goal_coordinates = goal_coords;
  _goal->setPose(_goal_coordinates);
}

template<typename NodeT>
bool AStarAlgorithm<NodeT>::areInputsValid()
{
  // Check if graph was filled in
  if (_graph.empty()) {
    throw std::runtime_error("Failed to compute path, no costmap given.");
  }

  // Check if points were filled in
  if (!_start || !_goal) {
    throw std::runtime_error("Failed to compute path, no valid start or goal given.");
  }

  // Check if ending point is valid
  if (getToleranceHeuristic() < 0.001 &&
    !_goal->isNodeValid(_traverse_unknown, _collision_checker))
  {
    throw nav2_core::GoalOccupied("Goal was in lethal cost");
  }

  // Note: We do not check the if the start is valid because it is cleared
  return true;
}

template<typename NodeT>
bool AStarAlgorithm<NodeT>::createPath(
  CoordinateVector & path, int & iterations,
  const float & tolerance,
  std::function<bool()> cancel_checker,
  std::vector<std::tuple<float, float, float>> * expansions_log)
{
  steady_clock::time_point start_time = steady_clock::now();
  SearchTiming timing(start_time, _max_planning_time, iterations, _queue);
  // The caller's pre-search times describe this call only: forget them when it returns or
  // throws, so a later search cannot print them as its own. Fatal-log context, nothing else.
  struct PreSearchTimesReset
  {
    double & lock_wait_ms;
    double & pre_search_ms;
    ~PreSearchTimesReset()
    {
      lock_wait_ms = std::numeric_limits<double>::quiet_NaN();
      pre_search_ms = std::numeric_limits<double>::quiet_NaN();
    }
  } pre_search_times_reset{_lock_wait_ms, _pre_search_ms};
  _tolerance = tolerance;
  _best_heuristic_node = {std::numeric_limits<float>::max(), 0};
  clearQueue();
  // A deferred analytic shot holds node pointers of one search's graph.
  if (_expander) {
    _expander->clearDeferredShot();
  }
  timing.emit("start", _queue.size());

  timing.outcome = "invalid_input";
  if (!areInputsValid()) {
    return false;
  }

  timing.outcome = "exception";

  // 0) Add starting point to the open set
  addNode(0.0, getStart());
  getStart()->setAccumulatedCost(0.0);

  // Optimization: preallocate all variables
  NodePtr current_node = nullptr;
  NodePtr neighbor = nullptr;
  NodePtr expansion_result = nullptr;
  float g_cost = 0.0;
  NodeVector neighbors;
  int approach_iterations = 0;
  NeighborIterator neighbor_iterator;
  int analytic_iterations = 0;
  int closest_distance = std::numeric_limits<int>::max();

  // The search is about to end without reaching the goal. If a gear-changing analytic shot
  // was deferred on the way, it is an exact, collision-checked path to the goal: use it.
  const auto deferred_shot_path = [&, this]() -> bool {
      NodePtr deferred_goal = _expander->takeDeferredShot(getGoal());
      if (deferred_goal == nullptr) {
        return false;
      }
      path.clear();
      const bool found = deferred_goal->backtracePath(path);
      timing.outcome = found ? "deferred_shot" : "backtrace_failed";
      return found;
    };

  // Given an index, return a node ptr reference if its collision-free and valid
  const uint64_t max_index = static_cast<uint64_t>(getSizeX()) *
    static_cast<uint64_t>(getSizeY()) *
    static_cast<uint64_t>(getSizeDim3());
  NodeGetter neighborGetter =
    [&, this](const uint64_t & index, NodePtr & neighbor_rtn) -> bool
    {
      if (index >= max_index) {
        return false;
      }

      neighbor_rtn = addToGraph(index);
      return true;
    };

  while (iterations < getMaxIterations() && !_queue.empty()) {
    // Check for planning timeout and cancel only on every Nth iteration
    if (iterations % _terminal_checking_interval == 0) {
      if (cancel_checker()) {
        timing.outcome = "cancelled";
        throw nav2_core::PlannerCancelled("Planner was cancelled");
      }
      std::chrono::duration<double> planning_duration =
        std::chrono::duration_cast<std::chrono::duration<double>>(steady_clock::now() - start_time);
      if (_max_planning_time > 0.0 &&
        static_cast<double>(planning_duration.count()) >= _max_planning_time)
      {
        const double search_ms = planning_duration.count() * 1000.0;
        RCLCPP_FATAL(
          rclcpp::get_logger("SmacPlannerHybrid"),
          "CRITICAL TIMING FAILURE: SmacPlannerHybrid exceeded hard planning time ceiling of "
          "%.1f ms (took %.1f ms)! Costmap lock wait: %s, Pre-search setup: %s, "
          "Search: %.1f ms, Total: %s, Iterations: %i, Best heuristic dist: %s, "
          "Queue size: %zu, Path found: no (search still running). Hard terminating planner.",
          _max_planning_time * 1000.0, search_ms,
          fatalLogMs(_lock_wait_ms).c_str(),
          fatalLogMs(_pre_search_ms - _lock_wait_ms).c_str(), search_ms,
          fatalLogMs(_pre_search_ms + search_ms).c_str(), iterations,
          fatalLogHeuristicDistance(_best_heuristic_node.first).c_str(), _queue.size());
        timing.emit("deadline", _queue.size());
        std::abort();
      }
    }

    if (timing.enabled && iterations % _terminal_checking_interval == 0 &&
      timing.last_checkpoint != iterations)
    {
      timing.emit("checkpoint", _queue.size());
      timing.last_checkpoint = iterations;
    }

    // 1) Pick Nbest from O s.t. min(f(Nbest)), remove from queue
    if (timing.enabled) {
      timing.sample_iteration();
    }
    auto phase_start = timing.tick();
    current_node = getNextNode();
    timing.add(0, phase_start);

    // Save current node coordinates for debug
    if (expansions_log) {
      populateExpansionsLog(current_node, expansions_log);
    }

    // We allow for nodes to be queued multiple times in case
    // shorter paths result in it, but we can visit only once
    // Also a chance to perform last-checks necessary.
    if (onVisitationCheckNode(current_node)) {
      continue;
    }

    iterations++;
    if (timing.sampling) {
      ++timing.sampled_expansions;
    }

    // 2) Mark Nbest as visited
    current_node->visited();

    // 2.1) Use an analytic expansion (if available) to generate a path
    expansion_result = nullptr;
    phase_start = timing.tick();
    expansion_result = _expander->tryAnalyticExpansion(
      current_node, getGoal(), neighborGetter, analytic_iterations, closest_distance);
    timing.add(1, phase_start);
    if (expansion_result != nullptr) {
      current_node = expansion_result;
    }

    // 3) Check if we're at the goal, backtrace if required
    if (isGoal(current_node)) {
      const bool found = current_node->backtracePath(path);
      timing.outcome = found ? "goal" : "backtrace_failed";
      _expander->clearDeferredShot();
      return found;
    } else if (_best_heuristic_node.first < getToleranceHeuristic()) {
      // Optimization: Let us find when in tolerance and refine within reason
      approach_iterations++;
      if (approach_iterations >= getOnApproachMaxIterations()) {
        if (deferred_shot_path()) {
          return true;
        }
        const bool found = _graph.at(_best_heuristic_node.second).backtracePath(path);
        timing.outcome = found ? "tolerance" : "backtrace_failed";
        return found;
      }
    }

    // 4) Expand neighbors of Nbest not visited
    neighbors.clear();
    phase_start = timing.tick();
    current_node->getNeighbors(neighborGetter, _collision_checker, _traverse_unknown, neighbors);
    timing.add(2, phase_start);
    phase_start = timing.tick();

    for (neighbor_iterator = neighbors.begin();
      neighbor_iterator != neighbors.end(); ++neighbor_iterator)
    {
      neighbor = *neighbor_iterator;

      // 4.1) Compute the cost to go to this node
      g_cost = current_node->getAccumulatedCost() + current_node->getTraversalCost(neighbor);

      // 4.2) If this is a lower cost than prior, we set this as the new cost and new approach
      if (g_cost < neighbor->getAccumulatedCost()) {
        neighbor->setAccumulatedCost(g_cost);
        neighbor->parent = current_node;

        // 4.3) Add to queue with heuristic cost
        addNode(g_cost + getHeuristicCost(neighbor), neighbor);
      }
    }
    timing.add(3, phase_start);
  }

  if (deferred_shot_path()) {
    return true;
  }

  if (_best_heuristic_node.first < getToleranceHeuristic()) {
    // Preserve the search result; report the cap separately from queue exhaustion.
    const bool found = _graph.at(_best_heuristic_node.second).backtracePath(path);
    timing.outcome = iterations >= getMaxIterations() ? "max_iterations" :
      (found ? "exhausted_tolerance" : "backtrace_failed");
    return found;
  }

  timing.outcome = iterations >= getMaxIterations() ? "max_iterations" : "no_path";
  return false;
}

template<typename NodeT>
bool AStarAlgorithm<NodeT>::isGoal(NodePtr & node)
{
  return node == getGoal();
}

template<typename NodeT>
typename AStarAlgorithm<NodeT>::NodePtr & AStarAlgorithm<NodeT>::getStart()
{
  return _start;
}

template<typename NodeT>
typename AStarAlgorithm<NodeT>::NodePtr & AStarAlgorithm<NodeT>::getGoal()
{
  return _goal;
}

template<typename NodeT>
typename AStarAlgorithm<NodeT>::NodePtr AStarAlgorithm<NodeT>::getNextNode()
{
  NodeBasic<NodeT> node = _queue.top().second;
  _queue.pop();
  node.processSearchNode();
  return node.graph_node_ptr;
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::addNode(const float & cost, NodePtr & node)
{
  NodeBasic<NodeT> queued_node(node->getIndex());
  queued_node.populateSearchNode(node);
  _queue.emplace(cost, queued_node);
}

template<typename NodeT>
float AStarAlgorithm<NodeT>::getHeuristicCost(const NodePtr & node)
{
  const Coordinates node_coords =
    NodeT::getCoords(node->getIndex(), getSizeX(), getSizeDim3());
  float heuristic = NodeT::getHeuristicCost(
    node_coords, _goal_coordinates);

  if (heuristic < _best_heuristic_node.first) {
    _best_heuristic_node = {heuristic, node->getIndex()};
  }

  return heuristic;
}

template<typename NodeT>
bool AStarAlgorithm<NodeT>::onVisitationCheckNode(const NodePtr & current_node)
{
  return current_node->wasVisited();
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::clearQueue()
{
  NodeQueue q;
  std::swap(_queue, q);
}

template<typename NodeT>
void AStarAlgorithm<NodeT>::clearGraph()
{
  if (_expander) {
    _expander->clearDeferredShot();
  }
  Graph g;
  std::swap(_graph, g);
  _graph.reserve(100000);
}

template<typename NodeT>
int & AStarAlgorithm<NodeT>::getMaxIterations()
{
  return _max_iterations;
}

template<typename NodeT>
int & AStarAlgorithm<NodeT>::getOnApproachMaxIterations()
{
  return _max_on_approach_iterations;
}

template<typename NodeT>
float & AStarAlgorithm<NodeT>::getToleranceHeuristic()
{
  return _tolerance;
}

template<typename NodeT>
unsigned int & AStarAlgorithm<NodeT>::getSizeX()
{
  return _x_size;
}

template<typename NodeT>
unsigned int & AStarAlgorithm<NodeT>::getSizeY()
{
  return _y_size;
}

template<typename NodeT>
unsigned int & AStarAlgorithm<NodeT>::getSizeDim3()
{
  return _dim3_size;
}

// Instantiate algorithm for the supported template types
template class AStarAlgorithm<Node2D>;
template class AStarAlgorithm<NodeHybrid>;
template class AStarAlgorithm<NodeLattice>;

}  // namespace nav2_smac_planner
