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

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/inflation_layer.hpp"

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

int GridCollisionChecker::nearestBin(const float & angle_bin, const int num_bins)
{
  // Wrap before rounding, in floating point: any finite heading lands in [0, num_bins), and
  // the two names of one heading (-0.5 and num_bins - 0.5) round to the same bin.
  double wrapped = std::fmod(static_cast<double>(angle_bin), static_cast<double>(num_bins));
  if (wrapped < 0.0) {
    wrapped += static_cast<double>(num_bins);
  }
  return static_cast<int>(std::floor(wrapped + 0.5)) % num_bins;
}

bool GridCollisionChecker::inCollision(
  const float & x,
  const float & y,
  const float & angle_bin,
  const bool & traverse_unknown)
{
  const bool collision = poseInCollision(x, y, angle_bin, traverse_unknown);
  // Validity is the test above alone. The outline clearance cost (default off) only raises
  // the cost of a valid pose: the node cost is max(pose cell cost, outline cost).
  if (!collision && !std::isnan(center_cost_)) {
    if (footprintBandCostActive()) {
      center_cost_ = applyFootprintBandCost(x, y, angle_bin, center_cost_);
    } else if (footprintClearanceCostActive()) {
      center_cost_ = std::max(center_cost_, getFootprintClearanceCost(x, y, angle_bin));
    }
  }
  return collision;
}

bool GridCollisionChecker::poseInCollision(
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
    const int bin = nearestBin(angle_bin, num_bins);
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

namespace
{

// One-dimensional squared distance transform to cell edges, after Felzenszwalb and
// Huttenlocher ("Distance Transforms of Sampled Functions", 2012).
// d[p] = min over q of f[q] + h(p - q), with h(0) = 0 and h(t) = (|t| - 1/2)^2 otherwise: the
// squared distance, along one axis, from the centre of cell p to the near edge of cell q.
// Since (|t| + 1/2)^2 >= (|t| - 1/2)^2, this is min(f[p], E(p - 1/2), E(p + 1/2)), where E is
// the lower envelope of the parabolas f[q] + (x - q)^2. h(dx) + h(dy) is the squared distance
// from a cell centre to a whole cell (a square), so the two passes give the exact distance to
// the nearest obstacle cell's edge.
// f: input, d: output, both of n values spaced one unit apart, in float: the squared
// distances are whole or quarter cells squared, exact in float below 2^22 cells squared
// (about 2000 cells); the far value stays finite. The parabola intersections z are computed
// in double. v and z are scratch space of n and n + 1 values.
void squaredEdgeDistanceTransform1D(
  const float * f, float * d, const int n, std::vector<int> & v, std::vector<double> & z)
{
  const auto intersection = [f](const int q, const int p) {
      return ((static_cast<double>(f[q]) + static_cast<double>(q) * q) -
             (static_cast<double>(f[p]) + static_cast<double>(p) * p)) / (2.0 * q - 2.0 * p);
    };
  int k = 0;
  v[0] = 0;
  z[0] = -std::numeric_limits<double>::infinity();
  z[1] = std::numeric_limits<double>::infinity();
  for (int q = 1; q < n; q++) {
    double s = intersection(q, v[k]);
    while (s <= z[k]) {
      k--;
      s = intersection(q, v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = std::numeric_limits<double>::infinity();
  }
  // Evaluate the envelope at q - 1/2 and at q + 1/2; both query sequences increase
  int lower = 0;
  int upper = 0;
  for (int q = 0; q < n; q++) {
    const double below = static_cast<double>(q) - 0.5;
    const double above = static_cast<double>(q) + 0.5;
    while (z[lower + 1] < below) {
      lower++;
    }
    while (z[upper + 1] < above) {
      upper++;
    }
    const double off_below = below - static_cast<double>(v[lower]);
    const double off_above = above - static_cast<double>(v[upper]);
    d[q] = static_cast<float>(
      std::min(
        static_cast<double>(f[q]), std::min(
          off_below * off_below + f[v[lower]], off_above * off_above + f[v[upper]])));
  }
}

}  // namespace

void GridCollisionChecker::buildOutlineOffsets()
{
  const double resolution = costmap_->getResolution();
  if (unoriented_footprint_ == outline_footprint_ && resolution == outline_resolution_ &&
    outline_offsets_.size() == angles_.size())
  {
    return;
  }
  outline_offsets_.clear();
  outline_edges_.clear();
  outline_radius_m_ = 0.0;
  outline_footprint_ = unoriented_footprint_;
  outline_resolution_ = resolution;
  const nav2_costmap_2d::Footprint & footprint = unoriented_footprint_;
  if (footprint.empty() || !(resolution > 0.0)) {
    return;
  }

  // The outline in the robot frame, in metres: every vertex, then points along each edge
  // (the last vertex joins the first) no more than one cell apart.
  std::vector<std::pair<double, double>> outline;
  const size_t n = footprint.size();
  for (size_t i = 0; i != n; i++) {
    const auto & a = footprint[i];
    const auto & b = footprint[(i + 1) % n];
    const double length = std::hypot(b.x - a.x, b.y - a.y);
    const unsigned int steps = std::max(
      1u, static_cast<unsigned int>(std::ceil(length / resolution)));
    // Samples [first, first + steps) of this edge; its end vertex is the next edge's first
    outline_edges_.push_back({outline.size(), steps, static_cast<float>(length / resolution)});
    for (unsigned int s = 0; s != steps; s++) {
      const double t = static_cast<double>(s) / static_cast<double>(steps);
      outline.emplace_back(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
    }
  }
  for (const auto & p : outline) {
    outline_radius_m_ = std::max(outline_radius_m_, std::hypot(p.first, p.second));
  }

  // Oriented per heading bin, in cells
  outline_offsets_.reserve(angles_.size());
  for (const float angle : angles_) {
    const double sin_th = std::sin(angle);
    const double cos_th = std::cos(angle);
    std::vector<std::pair<float, float>> oriented;
    oriented.reserve(outline.size());
    for (const auto & p : outline) {
      oriented.emplace_back(
        static_cast<float>((p.first * cos_th - p.second * sin_th) / resolution),
        static_cast<float>((p.first * sin_th + p.second * cos_th) / resolution));
    }
    outline_offsets_.push_back(std::move(oriented));
  }
}

void GridCollisionChecker::rebuildClearanceField(const bool traverse_unknown)
{
  const unsigned int size_x = costmap_->getSizeInCellsX();
  const unsigned int size_y = costmap_->getSizeInCellsY();
  const size_t cells = static_cast<size_t>(size_x) * size_y;
  const unsigned char * char_map = costmap_->getCharMap();
  const double resolution = costmap_->getResolution();

  // Nothing is kept until the whole build has succeeded: if an allocation throws, the cache
  // stays invalid and the next plan rebuilds it.
  clearance_field_valid_ = false;

  // Obstacles are lethal cells, and unknown cells when unknown space may not be traversed
  // (as the footprint test treats them then). Inflated cells are not obstacles.
  std::vector<unsigned char> mask(cells);
  bool any_obstacle = false;
  for (size_t i = 0; i != cells; i++) {
    mask[i] = isClearanceObstacle(char_map[i], traverse_unknown) ? 1 : 0;
    any_obstacle = any_obstacle || mask[i];
  }

  std::vector<float> field;
  if (any_obstacle) {
    // Exact squared distance from each cell centre to the nearest obstacle cell's edge (the
    // nearest point of that cell's square), in cells: along y, then along x
    const float far = std::numeric_limits<float>::max() / 4.0f;
    std::vector<float> squared(cells);
    for (size_t i = 0; i != cells; i++) {
      squared[i] = mask[i] ? 0.0f : far;
    }
    const unsigned int longest = std::max(size_x, size_y);
    std::vector<float> f(longest), d(longest);
    std::vector<double> z(longest + 1);
    std::vector<int> v(longest);
    for (unsigned int x = 0; x != size_x; x++) {
      for (unsigned int y = 0; y != size_y; y++) {
        f[y] = squared[static_cast<size_t>(y) * size_x + x];
      }
      squaredEdgeDistanceTransform1D(f.data(), d.data(), static_cast<int>(size_y), v, z);
      for (unsigned int y = 0; y != size_y; y++) {
        squared[static_cast<size_t>(y) * size_x + x] = d[y];
      }
    }
    field.resize(cells);
    for (unsigned int y = 0; y != size_y; y++) {
      const float * row = squared.data() + static_cast<size_t>(y) * size_x;
      squaredEdgeDistanceTransform1D(row, d.data(), static_cast<int>(size_x), v, z);
      for (unsigned int x = 0; x != size_x; x++) {
        field[static_cast<size_t>(y) * size_x + x] =
          static_cast<float>(std::sqrt(static_cast<double>(d[x])) * resolution);
      }
    }
  }
  // An empty field means nothing to be near: every pose reads free

  // Commit
  clearance_field_.swap(field);
  clearance_field_mask_.swap(mask);
  clearance_field_size_x_ = size_x;
  clearance_field_size_y_ = size_y;
  clearance_field_origin_x_ = costmap_->getOriginX();
  clearance_field_origin_y_ = costmap_->getOriginY();
  clearance_field_resolution_ = resolution;
  clearance_field_builds_++;
  clearance_field_valid_ = true;
}

bool GridCollisionChecker::isClearanceObstacle(
  const unsigned char cost, const bool traverse_unknown)
{
  return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
         (cost == nav2_costmap_2d::NO_INFORMATION && !traverse_unknown);
}

void GridCollisionChecker::prepareFootprintClearanceCost(const bool traverse_unknown)
{
  clearance_ready_ = false;
  band_evaluations_ = 0;
  band_hits_ = 0;
  if (!(footprint_clearance_enabled_ || band_enabled_) || footprint_is_radius_ || !costmap_ros_ ||
    !costmap_)
  {
    return;
  }
  const auto inflation = nav2_costmap_2d::InflationLayer::getInflationLayer(costmap_ros_);
  if (!inflation) {
    if (clock_) {
      RCLCPP_ERROR_THROTTLE(
        logger_, *clock_, 30000,
        "footprint_clearance_cost is on, but the planner costmap has no inflation layer to "
        "take its curve from: the outline clearance cost is not applied.");
    }
    return;
  }
  const auto layered = costmap_ros_->getLayeredCostmap();
  const double k = inflation->getCostScalingFactor();
  const double cutoff = inflation->getInflationRadius() - layered->getInscribedRadius();
  if (!(k > 0.0) || !(cutoff > 0.0) || !std::isfinite(k) || !std::isfinite(cutoff)) {
    if (clock_) {
      RCLCPP_ERROR_THROTTLE(
        logger_, *clock_, 30000,
        "footprint_clearance_cost is on, but the inflation layer gives no usable curve "
        "(cost_scaling_factor %f, inflation radius minus inscribed radius %f): the outline "
        "clearance cost is not applied.", k, cutoff);
    }
    return;
  }

  buildOutlineOffsets();
  if (outline_offsets_.empty()) {
    return;
  }

  clearance_k_ = static_cast<float>(k);
  clearance_cutoff_m_ = static_cast<float>(cutoff);
  // No outline sample is farther from the pose than the circumscribed radius, so a pose
  // farther than that plus the cutoff from every obstacle has no outline sample inside the
  // cutoff. The field is exact at cell centres but read bilinearly between them, which can be
  // off from the exact distance by up to half a cell diagonal (about 0.71 cell) at each of the
  // two reads: sqrt(2) cells of slack keeps the skip from dropping a pose whose outline reads
  // inside the cutoff.
  const double circumscribed = std::max(layered->getCircumscribedRadius(), outline_radius_m_);
  clearance_gate_m_ = static_cast<float>(
    circumscribed + cutoff + std::sqrt(2.0) * costmap_->getResolution());
  // PROTOTYPE band: the same skip, with the band in place of the cutoff
  band_gate_m_ = static_cast<float>(
    circumscribed + band_m_ + std::sqrt(2.0) * costmap_->getResolution());

  // The costmap has no update stamp. The field depends only on which cells are obstacles
  // (lethal, and unknown when not traversable) and on the grid: compare that obstacle mask,
  // the size, origin and resolution with what the field was built from, and rebuild on any
  // difference. A change of the unknown rule (allow_unknown) changes the mask where there are
  // unknown cells. A re-created downsampled costmap with the same obstacles needs no rebuild.
  const unsigned int size_x = costmap_->getSizeInCellsX();
  const unsigned int size_y = costmap_->getSizeInCellsY();
  const size_t cells = static_cast<size_t>(size_x) * size_y;
  bool same = clearance_field_valid_ &&
    clearance_field_size_x_ == size_x && clearance_field_size_y_ == size_y &&
    clearance_field_origin_x_ == costmap_->getOriginX() &&
    clearance_field_origin_y_ == costmap_->getOriginY() &&
    clearance_field_resolution_ == costmap_->getResolution() &&
    clearance_field_mask_.size() == cells;
  if (same) {
    const unsigned char * char_map = costmap_->getCharMap();
    for (size_t i = 0; i != cells; i++) {
      const unsigned char obstacle = isClearanceObstacle(char_map[i], traverse_unknown) ? 1 : 0;
      if (clearance_field_mask_[i] != obstacle) {
        same = false;
        break;
      }
    }
  }
  if (!same) {
    rebuildClearanceField(traverse_unknown);
  }
  clearance_ready_ = true;
}

float GridCollisionChecker::getClearanceDistance(const float & x, const float & y) const
{
  const float infinity = std::numeric_limits<float>::infinity();
  if (!clearance_field_valid_ || clearance_field_.empty()) {
    return infinity;
  }
  const unsigned int size_x = clearance_field_size_x_;
  const unsigned int size_y = clearance_field_size_y_;
  // The field must match the grid it is indexed with
  if (clearance_field_.size() != static_cast<size_t>(size_x) * size_y) {
    return infinity;
  }
  // Off the map: free. Validity treats such poses through the footprint test, unchanged.
  if (!std::isfinite(x) || !std::isfinite(y) || x < 0.0f || y < 0.0f ||
    x >= static_cast<float>(size_x) || y >= static_cast<float>(size_y))
  {
    return infinity;
  }
  // Field values sit at cell centres (i + 0.5); within half a cell of the map's edge the
  // edge cells' values are held
  const double u = std::clamp(static_cast<double>(x) - 0.5, 0.0, static_cast<double>(size_x - 1));
  const double w = std::clamp(static_cast<double>(y) - 0.5, 0.0, static_cast<double>(size_y - 1));
  const unsigned int i0 = static_cast<unsigned int>(u);
  const unsigned int j0 = static_cast<unsigned int>(w);
  const unsigned int i1 = std::min(i0 + 1, size_x - 1);
  const unsigned int j1 = std::min(j0 + 1, size_y - 1);
  const double fu = u - i0;
  const double fw = w - j0;
  const auto at = [this, size_x](unsigned int i, unsigned int j) {
      return static_cast<double>(clearance_field_[static_cast<size_t>(j) * size_x + i]);
    };
  const double bottom = at(i0, j0) * (1.0 - fu) + at(i1, j0) * fu;
  const double top = at(i0, j1) * (1.0 - fu) + at(i1, j1) * fu;
  return static_cast<float>(bottom * (1.0 - fw) + top * fw);
}

float GridCollisionChecker::getOutlineClearance(
  const float & x, const float & y, const float & angle_bin) const
{
  float minimum = std::numeric_limits<float>::infinity();
  const int num_bins = static_cast<int>(outline_offsets_.size());
  if (num_bins == 0 || !std::isfinite(angle_bin)) {
    return minimum;
  }
  const auto & offsets = outline_offsets_[nearestBin(angle_bin, num_bins)];
  const size_t count = offsets.size();
  const auto read = [&](size_t i) {
      return getClearanceDistance(x + offsets[i].first, y + offsets[i].second);
    };
  // Vertices first. The bilinear read changes by at most 1 m per metre along each axis, so by
  // at most sqrt(2) per unit length along an edge: no sample of an edge of length L reads
  // below min(its vertices) - sqrt(2) * L / 2. An edge whose bound is not below the minimum
  // found so far cannot lower it, and is skipped; the result is the same as reading every
  // sample. An edge with an off-map vertex (+infinity) gets no bound.
  std::vector<float> & vertex = outline_vertex_scratch_;
  vertex.resize(outline_edges_.size());
  for (size_t e = 0; e != outline_edges_.size(); e++) {
    vertex[e] = read(outline_edges_[e].first);
    minimum = std::min(minimum, vertex[e]);
  }
  const float half_sqrt2_cell =
    static_cast<float>(std::sqrt(2.0) / 2.0 * clearance_field_resolution_);
  for (size_t e = 0; e != outline_edges_.size(); e++) {
    const OutlineEdge & edge = outline_edges_[e];
    const float end = vertex[(e + 1) % outline_edges_.size()];
    if (std::isfinite(vertex[e]) && std::isfinite(end) &&
      std::min(vertex[e], end) - half_sqrt2_cell * edge.length_cells >= minimum)
    {
      continue;
    }
    for (size_t i = edge.first + 1; i < edge.first + edge.samples && i < count; i++) {
      minimum = std::min(minimum, read(i));
    }
  }
  return minimum;
}

float GridCollisionChecker::getFootprintClearanceCost(
  const float & x, const float & y, const float & angle_bin)
{
  if (!footprintClearanceCostActive()) {
    return 0.0f;
  }
  // Skip gate: one read at the pose
  if (!(getClearanceDistance(x, y) <= clearance_gate_m_)) {
    return 0.0f;
  }
  const float d = getOutlineClearance(x, y, angle_bin);
  if (!(d <= clearance_cutoff_m_)) {
    return 0.0f;
  }
  // The inflation layer's curve, measured from the outline instead of the inscribed circle
  const float max_cost = static_cast<float>(nav2_costmap_2d::MAX_NON_OBSTACLE);
  if (d <= 0.0f) {
    return max_cost;
  }
  return max_cost * std::exp(-clearance_k_ * d);
}

float GridCollisionChecker::applyFootprintBandCost(
  const float & x, const float & y, const float & angle_bin, const float & cost)
{
  // Skip gate: one read at the pose
  if (!(getClearanceDistance(x, y) <= band_gate_m_)) {
    return cost;
  }
  band_evaluations_++;
  const float d = std::max(0.0f, getOutlineClearance(x, y, angle_bin));
  if (!(d < band_m_)) {
    return cost;
  }
  band_hits_++;
  const float depth = (band_m_ - d) / band_m_;
  const float added = band_weight_ * depth * depth;
  // Express the added traversal factor as a raised pose cost, so the search's traversal cost
  // and the analytic shot scoring (both cost_penalty-scaled) carry it, as F1's cost did
  const float max_cost = static_cast<float>(nav2_costmap_2d::MAX_NON_OBSTACLE);
  const float n = cost / max_cost;
  float raised_n;
  if (band_quadratic_) {
    raised_n = std::sqrt(n * n + added / band_cost_penalty_);
  } else {
    raised_n = n + added / band_cost_penalty_;
  }
  return std::max(cost, std::min(max_cost, raised_n * max_cost));
}

}  // namespace nav2_smac_planner
