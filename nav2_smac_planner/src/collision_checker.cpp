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

#include "nav2_smac_planner/collision_checker.hpp"

#include <cmath>
#include <limits>

namespace nav2_smac_planner
{

GridCollisionChecker::GridCollisionChecker(
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
  unsigned int num_quantizations,
  rclcpp_lifecycle::LifecycleNode::SharedPtr node)
: FootprintCollisionChecker(costmap_ros ? costmap_ros->getCostmap() : nullptr)
{
  if (node) {
    clock_ = node->get_clock();
    logger_ = node->get_logger();
  }

  if (costmap_ros) {
    costmap_ros_ = costmap_ros;
  }

  // Convert number of regular bins into angles
  float bin_size = 2 * M_PI / static_cast<float>(num_quantizations);
  angles_.reserve(num_quantizations);
  for (unsigned int i = 0; i != num_quantizations; i++) {
    angles_.push_back(bin_size * i);
  }
}

// GridCollisionChecker::GridCollisionChecker(
//   nav2_costmap_2d::Costmap2D * costmap,
//   std::vector<float> & angles)
// : FootprintCollisionChecker(costmap),
//   angles_(angles)
// {
// }

void GridCollisionChecker::setFootprint(
  const nav2_costmap_2d::Footprint & footprint,
  const bool & radius,
  const double & possible_collision_cost)
{
  possible_collision_cost_ = static_cast<float>(possible_collision_cost);
  if (possible_collision_cost_ <= 0.0f && !radius && clock_) {
    RCLCPP_ERROR_THROTTLE(
      logger_, *clock_, 30000,
      "Inflation layer either not found or inflation is not set sufficiently for "
      "optimized non-circular collision checking capabilities. Set the inflation radius to at "
      "least the footprint's circumscribed radius plus sqrt(2) + 0.5 cells of the grid the planner "
      "searches. Until then every searched pose gets the full footprint test, which "
      "substantially impacts run-time performance.");
  }

  footprint_is_radius_ = radius;

  // Use radius, no caching required
  if (radius) {
    return;
  }

  // No change, no updates required
  if (footprint == unoriented_footprint_) {
    return;
  }

  oriented_footprints_.clear();
  if (footprint.empty()) {
    // Nothing to orient: inCollision() then goes by the pose's own cell alone
    unoriented_footprint_ = footprint;
    return;
  }
  oriented_footprints_.reserve(angles_.size());
  double sin_th, cos_th;
  geometry_msgs::msg::Point new_pt;
  const unsigned int footprint_size = footprint.size();

  // Precompute the orientation bins for checking to use
  for (unsigned int i = 0; i != angles_.size(); i++) {
    sin_th = sin(angles_[i]);
    cos_th = cos(angles_[i]);
    nav2_costmap_2d::Footprint oriented_footprint;
    oriented_footprint.reserve(footprint_size);

    for (unsigned int j = 0; j < footprint_size; j++) {
      new_pt.x = footprint[j].x * cos_th - footprint[j].y * sin_th;
      new_pt.y = footprint[j].x * sin_th + footprint[j].y * cos_th;
      oriented_footprint.push_back(new_pt);
    }

    oriented_footprints_.push_back(oriented_footprint);
  }

  unoriented_footprint_ = footprint;
}

bool GridCollisionChecker::inCollision(
  const float & x,
  const float & y,
  const float & angle_bin,
  const bool & traverse_unknown)
{
  // Do not expose the previous sample's cost if this query exits before reading a cell.
  center_cost_ = std::numeric_limits<float>::quiet_NaN();
  // Check to make sure cell is inside the map
  if (outsideRange(costmap_->getSizeInCellsX(), x) ||
    outsideRange(costmap_->getSizeInCellsY(), y))
  {
    return true;
  }
  // A downsampled copy of the map ends on a whole coarse cell, which can reach past the last
  // row or column of the map itself: a pose there is off the map.
  if (costmap_ros_) {
    const nav2_costmap_2d::Costmap2D * map = costmap_ros_->getCostmap();
    if (map != costmap_ && map != nullptr) {
      const double cell = costmap_->getResolution();
      const double wx = costmap_->getOriginX() + static_cast<double>(x) * cell;
      const double wy = costmap_->getOriginY() + static_cast<double>(y) * cell;
      if (wx < map->getOriginX() || wy < map->getOriginY() ||
        wx >= map->getOriginX() + map->getSizeInCellsX() * map->getResolution() ||
        wy >= map->getOriginY() + map->getSizeInCellsY() * map->getResolution())
      {
        return true;
      }
    }
  }
  // A heading that is not a number has no footprint to test
  if (!footprint_is_radius_ && !std::isfinite(angle_bin)) {
    return true;
  }

  // Assumes setFootprint already set
  // x and y are continuous cell coordinates: cell i covers [i, i + 1), as in
  // Costmap2D::worldToMapContinuous() and getWorldCoords(). The pose is in cell floor(x).
  center_cost_ = static_cast<float>(costmap_->getCost(
    static_cast<unsigned int>(x), static_cast<unsigned int>(y)));

  if (!footprint_is_radius_) {
    // if footprint, then we check for the footprint's points, but first see
    // if the robot is even potentially in an inscribed collision
    if (center_cost_ < possible_collision_cost_ && possible_collision_cost_ > 0.0f) {
      return false;
    }

    // If its inscribed, in collision, or unknown in the middle,
    // no need to even check the footprint, its invalid
    if (center_cost_ == UNKNOWN && !traverse_unknown) {
      return true;
    }

    if (center_cost_ == INSCRIBED || center_cost_ == OCCUPIED) {
      return true;
    }

    // if possible inscribed, need to check actual footprint pose.
    // Use precomputed oriented footprints are done on initialization,
    // offset by translation value to collision check
    // The footprint goes at the continuous pose the planner publishes (getWorldCoords()), not
    // at the middle of its cell: Costmap2D::mapToWorld() takes cell indices and would drop
    // the fractions. The heading is the nearest precomputed bin.
    const double wx = costmap_->getOriginX() + static_cast<double>(x) * costmap_->getResolution();
    const double wy = costmap_->getOriginY() + static_cast<double>(y) * costmap_->getResolution();
    geometry_msgs::msg::Point new_pt;
    const int num_bins = static_cast<int>(oriented_footprints_.size());
    if (num_bins == 0) {
      // No footprint was set: there is nothing to place. The pose's own cell was checked above.
      return false;
    }
    // Wrap before rounding, in floating point: any finite heading lands in [0, num_bins), and
    // the two names of one heading (-0.5 and num_bins - 0.5) round to the same bin.
    double wrapped = std::fmod(static_cast<double>(angle_bin), static_cast<double>(num_bins));
    if (wrapped < 0.0) {
      wrapped += static_cast<double>(num_bins);
    }
    const int bin = static_cast<int>(std::floor(wrapped + 0.5)) % num_bins;
    const nav2_costmap_2d::Footprint & oriented_footprint = oriented_footprints_[bin];
    nav2_costmap_2d::Footprint current_footprint;
    current_footprint.reserve(oriented_footprint.size());
    for (unsigned int i = 0; i < oriented_footprint.size(); ++i) {
      new_pt.x = wx + oriented_footprint[i].x;
      new_pt.y = wy + oriented_footprint[i].y;
      current_footprint.push_back(new_pt);
    }

    float footprint_cost = static_cast<float>(footprintCost(current_footprint));

    if (footprint_cost == UNKNOWN && traverse_unknown) {
      return false;
    }

    // if occupied or unknown and not to traverse unknown space
    return footprint_cost >= OCCUPIED;
  } else {
    // if radius, then we can check the center of the cost assuming inflation is used
    if (center_cost_ == UNKNOWN && traverse_unknown) {
      return false;
    }

    // if occupied or unknown and not to traverse unknown space
    return center_cost_ >= INSCRIBED;
  }
}

bool GridCollisionChecker::inCollision(
  const unsigned int & i,
  const bool & traverse_unknown)
{
  center_cost_ = costmap_->getCost(i);
  if (center_cost_ == UNKNOWN && traverse_unknown) {
    return false;
  }

  // if occupied or unknown and not to traverse unknown space
  return center_cost_ >= INSCRIBED;
}

float GridCollisionChecker::getCost()
{
  // Assumes inCollision called prior
  return static_cast<float>(center_cost_);
}

bool GridCollisionChecker::outsideRange(const unsigned int & max, const float & value)
{
  // Continuous cell coordinates: cell i covers [i, i + 1), so the map covers [0, max), as in
  // Costmap2D::worldToMapContinuous()
  return !std::isfinite(value) || value < 0.0f || value >= static_cast<float>(max);
}

}  // namespace nav2_smac_planner
