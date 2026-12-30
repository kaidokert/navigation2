// Copyright (c) 2020, Samsung Research America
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

#include <utility>
#include <vector>
#include <memory>

#include "nav2_costmap_2d/footprint_collision_checker.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_smac_planner/constants.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

#ifndef NAV2_SMAC_PLANNER__COLLISION_CHECKER_HPP_
#define NAV2_SMAC_PLANNER__COLLISION_CHECKER_HPP_

namespace nav2_smac_planner
{

/**
 * @class nav2_smac_planner::GridCollisionChecker
 * @brief A costmap grid collision checker
 */
class GridCollisionChecker
  : public nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *>
{
public:
  /**
   * @brief A constructor for nav2_smac_planner::GridCollisionChecker
   * for use when regular bin intervals are appropriate
   * @param costmap The costmap to collision check against
   * @param num_quantizations The number of quantizations to precompute footprint
   * @param node Node to extract clock and logger from
   * orientations for to speed up collision checking
   */
  GridCollisionChecker(
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap,
    unsigned int num_quantizations,
    rclcpp_lifecycle::LifecycleNode::SharedPtr node);

  /**
   * @brief A constructor for nav2_smac_planner::GridCollisionChecker
   * for use when irregular bin intervals are appropriate
   * @param costmap The costmap to collision check against
   * @param angles The vector of possible angle bins to precompute for
   * orientations for to speed up collision checking, in radians
   */
  // GridCollisionChecker(
  //   nav2_costmap_2d::Costmap2D * costmap,
  //   std::vector<float> & angles);

  /**
   * @brief Set the footprint to use with collision checker
   * @param footprint The footprint to collision check against
   * @param radius Whether or not the footprint is a circle and use radius collision checking
   */
  void setFootprint(
    const nav2_costmap_2d::Footprint & footprint,
    const bool & radius,
    const double & possible_collision_cost);

  /**
   * @brief Check if in collision with costmap and footprint at pose
   * @param x X coordinate of pose to check against
   * @param y Y coordinate of pose to check against
   * @param theta Angle bin number of pose to check against (NOT radians)
   * @param traverse_unknown Whether or not to traverse in unknown space
   * @return boolean if in collision or not.
   */
  bool inCollision(
    const float & x,
    const float & y,
    const float & theta,
    const bool & traverse_unknown);

  /**
   * @brief Check if in collision with costmap and footprint at pose
   * @param i Index to search collision status of
   * @param traverse_unknown Whether or not to traverse in unknown space
   * @return boolean if in collision or not.
   */
  bool inCollision(
    const unsigned int & i,
    const bool & traverse_unknown);

  /**
   * @brief Get cost at footprint pose in costmap
   * @return the cost at the pose in costmap
   */
  float getCost();

  /**
   * @brief Get the cost below which a pose's footprint test is skipped
   * @return the threshold given to setFootprint(); 0 or less means no pose is skipped
   */
  float getPossibleCollisionCost() const {return possible_collision_cost_;}

  /**
   * @brief Get the angles of the precomputed footprint orientations
   * @return the ordered vector of angles corresponding to footprints
   */
  std::vector<float> & getPrecomputedAngles()
  {
    return angles_;
  }

  /**
   * @brief Get costmap ros object for inflation layer params
   * @return Costmap ros
   */
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> getCostmapROS() {return costmap_ros_;}

  /**
   * @brief Check if value outside the range
   * @param min Minimum value of the range
   * @param max Maximum value of the range
   * @param value the value to check if it is within the range
   * @return boolean if in range or not
   */
  bool outsideRange(const unsigned int & max, const float & value);

  /**
   * @brief Turn the footprint outline clearance cost on or off (GENERIC, default off).
   * When on, inCollision(x, y, theta, ...) leaves validity unchanged, and for a valid pose
   * getCost() returns max(pose cell cost, outline cost). Only SmacPlannerHybrid sets it.
   * @param enabled Whether the outline clearance cost is applied
   */
  void setFootprintClearanceCost(const bool enabled) {footprint_clearance_enabled_ = enabled;}

  /**
   * @brief PROTOTYPE (F1b). Turn the band cost on or off. When on, it replaces the outline
   * clearance cost: a valid pose's cost is raised so that the search's traversal factor
   * (1 + cost_penalty * n^2, or 1 + cost_penalty * n when not quadratic, n = cost / 252)
   * gains weight * max(0, band - d_out)^2 / band^2, capped at cost 252.
   */
  void setFootprintBandCost(
    const bool enabled, const float band_m, const float weight,
    const float cost_penalty, const bool quadratic)
  {
    band_enabled_ = enabled;
    band_m_ = band_m;
    band_weight_ = weight;
    band_cost_penalty_ = cost_penalty;
    band_quadratic_ = quadratic;
  }

  /** @brief PROTOTYPE counters since the last prepare: outline evaluations, in-band poses */
  unsigned long long getBandEvaluations() const {return band_evaluations_;}
  unsigned long long getBandHits() const {return band_hits_;}

  /**
   * @brief Whether the outline clearance cost is on and its inputs are usable for this search
   * @return true when getCost() includes the outline cost
   */
  bool footprintClearanceCostActive() const
  {
    return footprint_clearance_enabled_ && !band_enabled_ && clearance_ready_ &&
           !footprint_is_radius_;
  }

  /** @brief PROTOTYPE: whether the band cost is on and usable for this search */
  bool footprintBandCostActive() const
  {
    return band_enabled_ && clearance_ready_ && !footprint_is_radius_ && band_m_ > 0.0f &&
           band_weight_ > 0.0f && band_cost_penalty_ > 0.0f;
  }

  /**
   * @brief PROTOTYPE: the pose cost raised by the band term (never lowered)
   */
  float applyFootprintBandCost(
    const float & x, const float & y, const float & angle_bin, const float & cost);

  /**
   * @brief Read the outline clearance inputs for one search: the inflation layer's
   * cost_scaling_factor and inflation radius, and the layered costmap's inscribed and
   * circumscribed radii. Rebuild the distance field when the searched costmap's obstacle
   * cells (lethal, plus unknown when not traversable), size, origin or resolution differ
   * from those it was built from. Call with the costmap locked, after setFootprint() and
   * setCostmap(). Does nothing while the option is off.
   * @param traverse_unknown Whether unknown cells may be traversed; when not, they are
   * obstacles for the distance field as well
   */
  void prepareFootprintClearanceCost(const bool traverse_unknown);

  /**
   * @brief The outline clearance cost of a pose, from the distance field: 252 at zero
   * clearance, 252 * exp(-k * d) up to the cutoff (inflation radius - inscribed radius),
   * 0 beyond it. Requires prepareFootprintClearanceCost().
   * @param x X coordinate of pose, continuous cells
   * @param y Y coordinate of pose, continuous cells
   * @param angle_bin Heading bin number of pose (NOT radians)
   * @return the outline cost, 0 when the term is inactive
   */
  float getFootprintClearanceCost(const float & x, const float & y, const float & angle_bin);

  /**
   * @brief The distance field read bilinearly at a point, in metres.
   * Distance convention: the field holds, at each cell centre, the exact Euclidean distance
   * to the nearest obstacle cell's edge (the nearest point of that cell's square), so an
   * obstacle cell reads 0 and its side neighbours half a cell. (The inflation layer measures
   * centre to centre instead; on a straight wall the two differ by half a cell.)
   * Exact at cell centres only: between them the bilinear read can differ from the exact
   * distance by up to half a cell diagonal (about 0.71 cell), most near obstacle corners;
   * across a straight wall's rows it is exact. A point inside an obstacle cell can read up
   * to about half a cell instead of 0.
   * Points off the map read +infinity (free).
   * @param x X coordinate, continuous cells
   * @param y Y coordinate, continuous cells
   * @return the distance in metres
   */
  float getClearanceDistance(const float & x, const float & y) const;

  /**
   * @brief Number of times the distance field was rebuilt (for tests of the cache)
   * @return the rebuild count
   */
  unsigned int getClearanceFieldBuilds() const {return clearance_field_builds_;}

  /**
   * @brief The minimum distance field reading on the oriented outline of a pose, in metres
   * @param x X coordinate of pose, continuous cells
   * @param y Y coordinate of pose, continuous cells
   * @param angle_bin Heading bin number of pose (NOT radians)
   * @return the minimum, +infinity when no outline is set
   */
  float getOutlineClearance(const float & x, const float & y, const float & angle_bin) const;

protected:
  /**
   * @brief The validity test of inCollision(x, y, theta, ...), which sets center_cost_
   */
  bool poseInCollision(
    const float & x,
    const float & y,
    const float & theta,
    const bool & traverse_unknown);

  /**
   * @brief The precomputed heading bin nearest to angle_bin, wrapped into [0, num_bins)
   */
  static int nearestBin(const float & angle_bin, const int num_bins);

  /**
   * @brief Precompute the outline sample offsets per heading bin, in cells of the searched
   * grid: every vertex, and points no more than one cell apart along each edge
   */
  void buildOutlineOffsets();

  /**
   * @brief Rebuild the exact Euclidean distance field from the searched costmap
   */
  void rebuildClearanceField(const bool traverse_unknown);

  /**
   * @brief Whether a cell is an obstacle of the distance field: lethal, or unknown when
   * unknown space may not be traversed
   */
  static bool isClearanceObstacle(const unsigned char cost, const bool traverse_unknown);

  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  std::vector<nav2_costmap_2d::Footprint> oriented_footprints_;
  nav2_costmap_2d::Footprint unoriented_footprint_;
  float center_cost_;
  bool footprint_is_radius_{false};
  std::vector<float> angles_;
  float possible_collision_cost_{-1};
  rclcpp::Logger logger_{rclcpp::get_logger("SmacPlannerCollisionChecker")};
  rclcpp::Clock::SharedPtr clock_;

  // Footprint outline clearance cost (default off)
  bool footprint_clearance_enabled_{false};
  // PROTOTYPE band cost (default off)
  bool band_enabled_{false};
  float band_m_{0.06f};
  float band_weight_{2.0f};
  float band_cost_penalty_{0.0f};
  bool band_quadratic_{true};
  float band_gate_m_{0.0f};
  unsigned long long band_evaluations_{0};
  unsigned long long band_hits_{0};
  // Inputs read for the current search are usable (inflation layer found, cutoff > 0)
  bool clearance_ready_{false};
  // cost_scaling_factor (1/m), cutoff = inflation radius - inscribed radius (m), and the
  // pose distance beyond which no outline sample can be inside the cutoff (m)
  float clearance_k_{0.0f};
  float clearance_cutoff_m_{0.0f};
  float clearance_gate_m_{0.0f};
  // Distance field in metres, one value per cell centre: distance to the nearest obstacle
  // cell's edge (see getClearanceDistance()); empty when the map has no obstacle
  std::vector<float> clearance_field_;
  bool clearance_field_valid_{false};
  // What the field was built from: which cells were obstacles (1) and the grid
  std::vector<unsigned char> clearance_field_mask_;
  unsigned int clearance_field_size_x_{0};
  unsigned int clearance_field_size_y_{0};
  double clearance_field_origin_x_{0.0};
  double clearance_field_origin_y_{0.0};
  double clearance_field_resolution_{0.0};
  unsigned int clearance_field_builds_{0};
  // Outline sample offsets per heading bin, in cells, and what they were built from
  std::vector<std::vector<std::pair<float, float>>> outline_offsets_;
  // Per footprint edge, the same for every bin: its first sample (its start vertex), its
  // number of samples, and its length in cells
  struct OutlineEdge
  {
    size_t first;
    size_t samples;
    float length_cells;
  };
  std::vector<OutlineEdge> outline_edges_;
  mutable std::vector<float> outline_vertex_scratch_;
  nav2_costmap_2d::Footprint outline_footprint_;
  double outline_resolution_{0.0};
  // Largest outline sample distance from the pose, in metres
  double outline_radius_m_{0.0};
};

}  // namespace nav2_smac_planner

#endif  // NAV2_SMAC_PLANNER__COLLISION_CHECKER_HPP_
