// Copyright (c) 2026 kaidokert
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

#ifndef NAV2_MPPI_CONTROLLER__TOOLS__CLEARANCE_FIELD_HPP_
#define NAV2_MPPI_CONTROLLER__TOOLS__CLEARANCE_FIELD_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "geometry_msgs/msg/point.hpp"

namespace mppi
{

/**
 * @class mppi::ClearanceField
 * @brief Clearance of points and footprint outlines to the obstacle cells of a costmap.
 *
 * Obstacle cells are the cells the critic's hard check treats as a collision: cost 254
 * (LETHAL_OBSTACLE), plus 255 (NO_INFORMATION) only when unknown space counts as a collision.
 * Every obstacle cell is a closed square of side `resolution`. Distances are measured to the
 * nearest point of those squares (edge frame), not to cell centres.
 *
 * The field is a feature transform: each cell stores the obstacle cell whose centre is nearest
 * to its own centre (exact Euclidean, Felzenszwalb-Huttenlocher lower envelope). A point's
 * clearance is the minimum exact point-to-square distance over the features stored at the
 * point's cell and its 8 neighbours. That is never below the true clearance; how far above it
 * can be is measured (clearance_field_tests) and bounded by kLookupToleranceCells.
 *
 * The field is cached by map size, resolution, origin and obstacle mask (never by pointer):
 * update() rebuilds it only when one of those changed.
 */
class ClearanceField
{
public:
  /// Returned when the map holds no obstacle cell.
  static constexpr float kNoObstacle = 1.0e9f;
  /**
   * Upper bound of the lookup's overestimate of the true clearance, in cells (the error scales
   * with the resolution), used by the Lipschitz pruning. Measured by clearance_field_tests, which
   * pin it: 1.82 mm (0.091 cell) on the recorded robot gate costmap, 0.0 on the SE corner one,
   * and 0.114 cell on random grids with walls and inside corners. 0.15 cell is that maximum
   * rounded up to a whole millimetre at the live 0.02 m grid (3 mm).
   */
  static constexpr float kLookupToleranceCells = 0.15f;

  /// kLookupToleranceCells in metres at the current resolution.
  float lookupTolerance() const
  {
    return kLookupToleranceCells * static_cast<float>(resolution_);
  }

  /**
   * @brief Rebuild the field when the map key changed
   * @param costs Row-major cell costs, size_x * size_y
   * @param unknown_is_obstacle Whether 255 cells count as obstacles
   * @return true if the field was rebuilt
   */
  bool update(
    const unsigned char * costs, unsigned int size_x, unsigned int size_y,
    double resolution, double origin_x, double origin_y, bool unknown_is_obstacle);

  /**
   * @brief Drop the field and its key; the next update() rebuilds
   */
  void reset();

  /**
   * @brief Clearance of one world point to the obstacle squares (lookup)
   * @return Distance in metres, kNoObstacle if the map has no obstacle cell
   */
  float pointClearance(double x, double y) const;

  /**
   * @brief Exact clearance of one world point over every obstacle square (O(cells), for tests)
   */
  float bruteForcePointClearance(double x, double y) const;

  /**
   * @brief Clearance of a footprint outline placed at a pose, capped
   *
   * The outline is the closed polygon of `footprint` at (x, y, yaw), each edge sampled at
   * fixed points no more than resolution / 2 apart (vertices included). The result is
   * min(cap, minimum over the samples of pointClearance()). With `prune`, samples that the
   * 1-Lipschitz bound (less lookupTolerance()) proves cannot go below the running minimum are
   * skipped, whole edges when (a + b - L) / 2 - tol >= best for end values a and b and length L,
   * and runs of samples within an edge. The pruned result equals the unpruned one exactly when
   * lookupTolerance() bounds the lookup error.
   * @param cap Upper bound of the result (the critic passes collision_margin_distance)
   */
  float outlineClearance(
    const std::vector<geometry_msgs::msg::Point> & footprint,
    double x, double y, double yaw, float cap, bool prune = true) const;

  /**
   * @brief Same outline samples as outlineClearance, each scored by bruteForcePointClearance
   */
  float bruteForceOutlineClearance(
    const std::vector<geometry_msgs::msg::Point> & footprint,
    double x, double y, double yaw, float cap) const;

  /// Whether update() has built a field for the current key.
  bool valid() const {return valid_;}
  /// Whether the field holds at least one obstacle cell.
  bool hasObstacles() const {return has_obstacles_;}
  /// Number of rebuilds so far.
  size_t buildCount() const {return build_count_;}
  /// Number of pointClearance() calls made by outlineClearance() so far (diagnostics).
  size_t lookupCount() const {return lookup_count_;}

protected:
  void build();

  template<typename PointFn>
  float outlineMin(
    const std::vector<geometry_msgs::msg::Point> & footprint,
    double x, double y, double yaw, float cap, bool prune, PointFn && point_fn) const;

  unsigned int size_x_{0};
  unsigned int size_y_{0};
  double resolution_{0.0};
  double origin_x_{0.0};
  double origin_y_{0.0};
  bool valid_{false};
  bool has_obstacles_{false};
  std::vector<uint8_t> mask_;
  // Feature cell of every cell, (x, y) in cells, or (-1, -1) when the map has no obstacle.
  std::vector<int16_t> feature_x_;
  std::vector<int16_t> feature_y_;
  std::vector<uint32_t> obstacle_cells_;
  size_t build_count_{0};
  mutable size_t lookup_count_{0};
};

}  // namespace mppi

#endif  // NAV2_MPPI_CONTROLLER__TOOLS__CLEARANCE_FIELD_HPP_
