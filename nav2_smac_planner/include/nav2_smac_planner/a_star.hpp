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

#ifndef NAV2_SMAC_PLANNER__A_STAR_HPP_
#define NAV2_SMAC_PLANNER__A_STAR_HPP_

#include <vector>
#include <iostream>
#include <unordered_map>
#include <memory>
#include <queue>
#include <utility>
#include <tuple>
#include <limits>
#include <cstddef>
#include "Eigen/Core"

#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_core/planner_exceptions.hpp"
#include "rclcpp/logger.hpp"

#include "nav2_smac_planner/thirdparty/robin_hood.h"
#include "nav2_smac_planner/analytic_expansion.hpp"
#include "nav2_smac_planner/node_2d.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/node_lattice.hpp"
#include "nav2_smac_planner/node_basic.hpp"
#include "nav2_smac_planner/types.hpp"
#include "nav2_smac_planner/constants.hpp"

namespace nav2_smac_planner
{

/**
 * @class nav2_smac_planner::AStarAlgorithm
 * @brief An A* implementation for planning in a costmap. Templated based on the Node type.
 */
template<typename NodeT>
class AStarAlgorithm
{
public:
  typedef NodeT * NodePtr;
  typedef robin_hood::unordered_node_map<uint64_t, NodeT> Graph;
  typedef std::vector<NodePtr> NodeVector;
  typedef std::pair<float, NodeBasic<NodeT>> NodeElement;
  typedef typename NodeT::Coordinates Coordinates;
  typedef typename NodeT::CoordinateVector CoordinateVector;
  typedef typename NodeVector::iterator NeighborIterator;
  typedef std::function<bool (const uint64_t &, NodeT * &)> NodeGetter;

  /**
   * @struct nav2_smac_planner::NodeComparator
   * @brief Node comparison for priority queue sorting
   */
  struct NodeComparator
  {
    bool operator()(const NodeElement & a, const NodeElement & b) const
    {
      return a.first > b.first;
    }
  };

  typedef std::priority_queue<NodeElement, std::vector<NodeElement>, NodeComparator> NodeQueue;

  /**
   * @brief A constructor for nav2_smac_planner::AStarAlgorithm
   */
  explicit AStarAlgorithm(const MotionModel & motion_model, const SearchInfo & search_info);

  /**
   * @brief A destructor for nav2_smac_planner::AStarAlgorithm
   */
  ~AStarAlgorithm();

  /**
   * @brief Initialization of the planner with defaults
   * @param allow_unknown Allow search in unknown space, good for navigation while mapping
   * @param max_iterations Maximum number of iterations to use while expanding search
   * @param max_on_approach_iterations Maximum number of iterations before returning a valid
   * path once within thresholds to refine path
   * comes at more compute time but smoother paths.
   * @param terminal_checking_interval Number of iterations to check if the task has been canceled or
   * or planning time exceeded
   * @param max_planning_time Maximum time (in seconds) to wait for a plan, createPath returns
   * false after this timeout
   */
  void initialize(
    const bool & allow_unknown,
    int & max_iterations,
    const int & max_on_approach_iterations,
    const int & terminal_checking_interval,
    const double & max_planning_time,
    const float & lookup_table_size,
    const unsigned int & dim_3_size);

  /**
   * @brief Creating path from given costmap, start, and goal
   * @param path Reference to a vector of indicies of generated path
   * @param num_iterations Reference to number of iterations to create plan
   * @param tolerance Reference to tolerance in costmap nodes
   * @param cancel_checker Function to check if the task has been canceled
   * @param expansions_log Optional expansions logged for debug
   * @return if plan was successful
   */
  bool createPath(
    CoordinateVector & path, int & num_iterations, const float & tolerance,
    std::function<bool()> cancel_checker,
    std::vector<std::tuple<float, float, float>> * expansions_log = nullptr);

  /**
   * @brief Sets the collision checker to use
   * @param collision_checker Collision checker to use for checking state validity
   */
  void setCollisionChecker(GridCollisionChecker * collision_checker);

  /** Set optional analytic-expansion diagnostics callback. */
  void setAnalyticExpansionTraceCallback(
    const typename AnalyticExpansion<NodeT>::TraceCallback & callback);
  void setAnalyticExpansionTraceRequestId(uint64_t request_id);
  uint64_t getAnalyticExpansionTraceOpportunities() const;
  uint64_t getAnalyticExpansionTraceScheduleSkips() const;
  uint64_t getAnalyticExpansionTraceAttempts() const;

  /**
   * @brief Report what the caller spent before createPath, for the hard planning
   * ceiling's fatal log line only. The search and the ceiling do not use it.
   * @param lock_wait_ms Time the caller waited for the costmap lock, in ms
   * @param pre_search_ms Time from the caller's planning start to createPath, in ms
   * (the lock wait included)
   * @note Valid for the next createPath call only: createPath forgets both values when it
   * returns or throws, and prints "n/a" for a search whose caller reported nothing.
   */
  void setPreSearchTimes(const double lock_wait_ms, const double pre_search_ms)
  {
    _lock_wait_ms = lock_wait_ms;
    _pre_search_ms = pre_search_ms;
  }

  /**
   * @brief Set the logger for the search's own log lines (the in-search hard planning
   * ceiling's fatal line). Planners pass their node's logger so the line reaches /rosout;
   * a logger from rclcpp::get_logger() that no node registered only reaches the console.
   * @param logger Logger to use; defaults to rclcpp::get_logger("SmacPlannerHybrid")
   */
  void setLogger(const rclcpp::Logger & logger) {_logger = logger;}

  /**
   * @brief Get the best heuristic distance to the goal seen by the last search
   * @return Best heuristic distance; numeric max before the first search and when the
   * search scored no node (e.g. an analytic expansion reached the goal from the start)
   */
  float getBestHeuristicDistance() const {return _best_heuristic_node.first;}

  /**
   * @brief Get the open-set size the last search ended with
   * @return Number of queued nodes
   */
  size_t getQueueSize() const {return _queue.size();}

  /**
   * @brief Set the goal for planning, as a node index
   * @param mx The node X index of the goal
   * @param my The node Y index of the goal
   * @param dim_3 The node dim_3 index of the goal
   */
  void setGoal(
    const float & mx,
    const float & my,
    const unsigned int & dim_3,
    const float & continuous_dim_3 = -1.0f);

  /**
   * @brief Set the starting pose for planning, as a node index
   * @param mx The node X index of the goal
   * @param my The node Y index of the goal
   * @param dim_3 The node dim_3 index of the goal
   */
  void setStart(
    const float & mx,
    const float & my,
    const unsigned int & dim_3);

  /**
   * @brief Get maximum number of iterations to plan
   * @return Reference to Maximum iterations parameter
   */
  int & getMaxIterations();

  /**
   * @brief Get pointer reference to starting node
   * @return Node pointer reference to starting node
   */
  NodePtr & getStart();

  /**
   * @brief Get pointer reference to goal node
   * @return Node pointer reference to goal node
   */
  NodePtr & getGoal();

  /**
   * @brief Get maximum number of on-approach iterations after within threshold
   * @return Reference to Maximum on-appraoch iterations parameter
   */
  int & getOnApproachMaxIterations();

  /**
   * @brief Get tolerance, in node nodes
   * @return Reference to tolerance parameter
   */
  float & getToleranceHeuristic();

  /**
   * @brief Get size of graph in X
   * @return Size in X
   */
  unsigned int & getSizeX();

  /**
   * @brief Get size of graph in Y
   * @return Size in Y
   */
  unsigned int & getSizeY();

  /**
   * @brief Get number of angle quantization bins (SE2) or Z coordinate  (XYZ)
   * @return Number of angle bins / Z dimension
   */
  unsigned int & getSizeDim3();

protected:
  /**
   * @brief Get pointer to next goal in open set
   * @return Node pointer reference to next heuristically scored node
   */
  inline NodePtr getNextNode();

  /**
   * @brief Add a node to the open set
   * @param cost The cost to sort into the open set of the node
   * @param node Node pointer reference to add to open set
   */
  inline void addNode(const float & cost, NodePtr & node);

  /**
   * @brief Adds node to graph
   * @param index Node index to add
   */
  inline NodePtr addToGraph(const uint64_t & index);

  /**
   * @brief Check if this node is the goal node
   * @param node Node pointer to check if its the goal node
   * @return if node is goal
   */
  inline bool isGoal(NodePtr & node);

  /**
   * @brief Get cost of heuristic of node
   * @param node Node pointer to get heuristic for
   * @return Heuristic cost for node
   */
  inline float getHeuristicCost(const NodePtr & node);

  /**
   * @brief Check if inputs to planner are valid
   * @return Are valid
   */
  inline bool areInputsValid();

  /**
   * @brief Clear hueristic queue of nodes to search
   */
  inline void clearQueue();

  /**
   * @brief Clear graph of nodes searched
   */
  inline void clearGraph();

  inline bool onVisitationCheckNode(const NodePtr & node);

  /**
   * @brief Populate a debug log of expansions for Hybrid-A* for visualization
   * @param node Node expanded
   * @param expansions_log Log to add not expanded to
   */
  inline void populateExpansionsLog(
    const NodePtr & node, std::vector<std::tuple<float, float, float>> * expansions_log);

  bool _traverse_unknown;
  bool _is_initialized;
  int _max_iterations;
  int _max_on_approach_iterations;
  int _terminal_checking_interval;
  double _max_planning_time;
  float _lookup_table_size{0.0f};
  float _tolerance;
  unsigned int _x_size;
  unsigned int _y_size;
  unsigned int _dim3_size;
  SearchInfo _search_info;

  Coordinates _goal_coordinates;
  NodePtr _start;
  NodePtr _goal;

  Graph _graph;
  NodeQueue _queue;

  MotionModel _motion_model;
  // Numeric max until a search scores a node (getBestHeuristicDistance).
  NodeHeuristicPair _best_heuristic_node{std::numeric_limits<float>::max(), 0};

  GridCollisionChecker * _collision_checker;
  nav2_costmap_2d::Costmap2D * _costmap;
  nav2_costmap_2d::Costmap2D * _last_heuristic_costmap{nullptr};
  unsigned int _last_heuristic_size_x{0u};
  unsigned int _last_heuristic_size_y{0u};
  std::unique_ptr<AnalyticExpansion<NodeT>> _expander;
  // Fatal-log context only; NaN unless a caller reported it (setPreSearchTimes) for the
  // createPath call in progress. createPath clears both when it returns or throws.
  double _lock_wait_ms{std::numeric_limits<double>::quiet_NaN()};
  double _pre_search_ms{std::numeric_limits<double>::quiet_NaN()};
  // Logger for the in-search fatal line; the planners set their node's (setLogger).
  rclcpp::Logger _logger{rclcpp::get_logger("SmacPlannerHybrid")};
};

}  // namespace nav2_smac_planner

#endif  // NAV2_SMAC_PLANNER__A_STAR_HPP_
