// Copyright (c) 2021, Samsung Research America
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

#ifndef NAV2_SMAC_PLANNER__ANALYTIC_EXPANSION_HPP_
#define NAV2_SMAC_PLANNER__ANALYTIC_EXPANSION_HPP_

#include <string>
#include <vector>
#include <list>
#include <memory>
#include <functional>
#include <cstdint>

#include "nav2_smac_planner/node_2d.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/node_lattice.hpp"
#include "nav2_smac_planner/types.hpp"
#include "nav2_smac_planner/constants.hpp"
#include "ompl/base/StateSpace.h"
#include "ompl/base/spaces/DubinsStateSpace.h"
#include "ompl/base/spaces/ReedsSheppStateSpace.h"

namespace nav2_smac_planner
{

/**
 * @class nav2_smac_planner::AnalyticCurveSampler
 * @brief Samples one analytic curve between two fixed states. interpolate(t, state) writes
 * exactly the state that state_space->interpolate(from, to, t, state) writes, but a Reeds-Shepp
 * or Dubins curve is solved once per sampler instead of once per sample: OMPL's four-argument
 * interpolate re-solves the curve on every call.
 * For Reeds-Shepp and Dubins, endpoints (t <= 0, t >= 1) are copied as their four-argument call
 * copies them; between them, OMPL's own cached overload interpolate(from, to, t, firstTime, path,
 * state) solves the curve on its first call (its symmetric-Dubins choice included) and reuses it.
 * Other state spaces use the four-argument call for every t.
 * Contract: state_space, from and to are non-null; from and to outlive the sampler and stay
 * unchanged while it is used; state is non-null and is neither from nor to. A subclass of
 * ReedsSheppStateSpace or DubinsStateSpace is sampled through the six-argument
 * interpolate(from, to, t, firstTime, path, state), not its four-argument one: a subclass that
 * changes interpolation must override the six-argument overload. nav2_smac_planner constructs only
 * the OMPL classes themselves.
 */
class AnalyticCurveSampler
{
public:
  AnalyticCurveSampler(
    const ompl::base::StateSpacePtr & state_space,
    const ompl::base::State * from,
    const ompl::base::State * to);

  // Holds raw pointers into state_space and a cached curve for from/to: not copyable or movable.
  AnalyticCurveSampler(const AnalyticCurveSampler &) = delete;
  AnalyticCurveSampler & operator=(const AnalyticCurveSampler &) = delete;
  AnalyticCurveSampler(AnalyticCurveSampler &&) = delete;
  AnalyticCurveSampler & operator=(AnalyticCurveSampler &&) = delete;

  void interpolate(double t, ompl::base::State * state);

private:
  ompl::base::StateSpacePtr state_space_;
  const ompl::base::State * from_;
  const ompl::base::State * to_;
  const ompl::base::ReedsSheppStateSpace * reeds_shepp_space_;
  const ompl::base::DubinsStateSpace * dubins_space_;
  bool first_time_{true};
  ompl::base::ReedsSheppStateSpace::ReedsSheppPath reeds_shepp_path_;
  ompl::base::DubinsStateSpace::DubinsPath dubins_path_;
};

template<typename NodeT>
class AnalyticExpansion
{
public:
  using TraceCallback = std::function<void(const std::string &)>;
  typedef NodeT * NodePtr;
  typedef typename NodeT::Coordinates Coordinates;
  typedef std::function<bool (const uint64_t &, NodeT * &)> NodeGetter;

  /**
   * @struct nav2_smac_planner::AnalyticExpansion::AnalyticExpansionNodes
   * @brief Analytic expansion nodes and associated metadata
   */
  struct AnalyticExpansionNode
  {
    AnalyticExpansionNode(
      NodePtr & node_in,
      Coordinates & initial_coords_in,
      Coordinates & proposed_coords_in,
      const float cell_cost_in = 0.0f)
    : node(node_in),
      initial_coords(initial_coords_in),
      proposed_coords(proposed_coords_in),
      cell_cost(cell_cost_in)
    {
    }

    NodePtr node;
    Coordinates initial_coords;
    Coordinates proposed_coords;
    float cell_cost{0.0f};
  };

  typedef std::vector<AnalyticExpansionNode> AnalyticExpansionNodes;

  /**
   * @brief Constructor for analytic expansion object
   */
  AnalyticExpansion(
    const MotionModel & motion_model,
    const SearchInfo & search_info,
    const bool & traverse_unknown,
    const unsigned int & dim_3_size);

  /**
   * @brief Sets the collision checker and costmap to use in expansion validation
   * @param collision_checker Collision checker to use
   */
  void setCollisionChecker(GridCollisionChecker * collision_checker);

  /** Set an optional callback for analytic-expansion diagnostic records. */
  void setTraceCallback(const TraceCallback & callback) {_trace_callback = callback;}
  void setTraceRequestId(uint64_t request_id)
  {
    _trace_request_id = request_id;
    _trace_opportunities = 0;
    _trace_schedule_skips = 0;
    _trace_request_attempts = 0;
    _gear_change_deferrals_used = 0;
    clearDeferredShot();
  }
  uint64_t getTraceOpportunities() const {return _trace_opportunities;}
  uint64_t getTraceScheduleSkips() const {return _trace_schedule_skips;}
  uint64_t getTraceRequestAttempts() const {return _trace_request_attempts;}

  /**
   * @brief Attempt an analytic path completion
   * @param node The node to start the analytic path from
   * @param goal The goal node to plan to
   * @param getter Gets a node at a set of coordinates
   * @param iterations Iterations to run over
   * @param best_cost Best heuristic cost to propertionally expand more closer to the goal
   * @return Node pointer reference to goal node if successful, else
   * return nullptr
   */
  NodePtr tryAnalyticExpansion(
    const NodePtr & current_node,
    const NodePtr & goal_node,
    const NodeGetter & getter, int & iterations, int & best_cost);

  /**
   * @brief Perform an analytic path expansion to the goal
   * @param node The node to start the analytic path from
   * @param goal The goal node to plan to
   * @param getter The function object that gets valid nodes from the graph
   * @param state_space State space to use for computing analytic expansions
   * @param reverse_only Plan with headings flipped by pi, so a forward-only state space
   * (Dubins) yields a reverse-only path
   * @return A set of analytically expanded nodes to the goal from current node, if possible
   */
  AnalyticExpansionNodes getAnalyticPath(
    const NodePtr & node, const NodePtr & goal,
    const NodeGetter & getter, const ompl::base::StateSpacePtr & state_space,
    const bool reverse_only = false);

  /**
   * @brief Takes final analytic expansion and appends to current expanded node
   * @param node The node to start the analytic path from
   * @param goal The goal node to plan to
   * @param expanded_nodes Expanded nodes to append to end of current search path
   * @return Node pointer to goal node if successful, else return nullptr
   */
  NodePtr setAnalyticPath(
    const NodePtr & node, const NodePtr & goal,
    const AnalyticExpansionNodes & expanded_nodes);

  /**
   * @brief Apply the best gear-changing shot that was deferred during this search, if any.
   * For a search that ends without reaching the goal: an exact, collision-checked path
   * to the goal was already found and set aside (analytic_gear_change_deferrals).
   * @param goal The goal node of the search
   * @return Node pointer to goal node if a deferred shot was kept, else nullptr
   */
  NodePtr takeDeferredShot(const NodePtr & goal);

  /**
   * @brief Forget the deferred shot. It holds node pointers of one search's graph, so it
   * must not outlive that search.
   */
  void clearDeferredShot();

  /** @brief True while a deferred gear-changing shot is kept for this search. */
  bool hasDeferredShot() const {return _deferred_shot.anchor != nullptr;}

  /**
   * @brief Takes an expanded nodes to clean up, if necessary, of any state
   * information that may be poluting it from a prior search iteration
   * @param expanded_nodes Expanded node to clean up from search
   */
  void cleanNode(const NodePtr & nodes);

protected:
  /**
   * @brief The cheapest gear-changing shot deferred so far in this search
   * (analytic_gear_change_deferrals), by whole-path cost: the accumulated cost of the node
   * it starts from plus its score.
   */
  struct DeferredShot
  {
    NodePtr anchor{nullptr};        // node the shot starts from (after the parent walk-back)
    AnalyticExpansionNodes nodes;
    float score{0.0f};              // scoringFn of the shot alone
    float path_cost{0.0f};          // anchor accumulated cost + score
    uint64_t attempt_id{0};
  };

  DeferredShot _deferred_shot;
  int _gear_change_deferrals_used{0};
  MotionModel _motion_model;
  SearchInfo _search_info;
  bool _traverse_unknown;
  unsigned int _dim_3_size;
  GridCollisionChecker * _collision_checker;
  std::list<std::unique_ptr<NodeT>> _detached_nodes;
  TraceCallback _trace_callback;
  uint64_t _trace_attempt_id{0};
  uint64_t _last_trace_attempt_id{0};
  uint64_t _trace_request_id{0};
  uint64_t _trace_opportunities{0};
  uint64_t _trace_schedule_skips{0};
  uint64_t _trace_request_attempts{0};
  float _trace_candidate_turning_radius{0.0f};
  const char * _trace_candidate_kind{"reeds_shepp"};
};

}  // namespace nav2_smac_planner

#endif  // NAV2_SMAC_PLANNER__ANALYTIC_EXPANSION_HPP_
