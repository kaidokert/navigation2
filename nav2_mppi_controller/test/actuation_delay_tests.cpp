// Copyright (c) 2026 Kaido Kert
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

// Actuation-delay model (FollowPath.{vx,wz}_{delay,lag}_s): default off is the stock path,
// rollouts replay the commands still in flight, the final check propagates the published
// sequence exactly like the scorer, and the in-flight buffer survives a fallback retry but
// not a reset or an idle gap.

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "nav2_mppi_controller/optimizer.hpp"

class RosLockGuard
{
public:
  RosLockGuard() {rclcpp::init(0, nullptr);}
  ~RosLockGuard() {rclcpp::shutdown();}
};
RosLockGuard g_rclcpp;

using namespace mppi;  // NOLINT

namespace
{

class DelayTester : public Optimizer
{
public:
  using Optimizer::CollisionReport;
  bool active() const {return delay_active_;}
  size_t vxSteps() const {return vx_delay_.steps;}
  size_t wzSteps() const {return wz_delay_.steps;}
  bool vxActive() const {return vx_delay_.active;}
  bool wzActive() const {return wz_delay_.active;}
  float wzAlpha() const {return wz_delay_.alpha;}
  size_t inFlight() const {return in_flight_.size();}
  void push(float vx, float wz) {pushInFlight(vx, wz);}
  void expire() {expireInFlight();}
  bool retry(bool fail) {return fallback(fail);}
  models::ControlSequence & sequence() {return control_sequence_;}
  models::State & state() {return state_;}
  void setSpeed(float vx, float wz)
  {
    state_.speed = geometry_msgs::msg::Twist{};
    state_.speed.linear.x = vx;
    state_.speed.angular.z = wz;
  }
  void setPose(double x, double y)
  {
    state_.pose = geometry_msgs::msg::PoseStamped{};
    state_.pose.header.frame_id = "map";
    state_.pose.pose.position.x = x;
    state_.pose.pose.position.y = y;
    state_.pose.pose.orientation.w = 1.0;
  }
  void rollouts(models::State & s) const {propagateRollouts(s);}
  void stock(models::State & s) const {updateStateVelocities(s);}
  // The scorer's trajectory of the given rollout state.
  models::Trajectories integrate(const models::State & s) const
  {
    models::Trajectories t;
    t.reset(s.vx.shape(0), s.vx.shape(1));
    integrateStateVelocities(t, s);
    return t;
  }
  // The production final check's forecast of control_sequence_.
  bool finalForecast(CollisionReport & report) const
  {
    return sequenceCollisionFree(control_sequence_, settings_.shift_control_sequence, &report);
  }
  size_t steps() const {return settings_.time_steps;}
};

struct Fixture
{
  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap;
  std::unique_ptr<ParametersHandler> params;
  DelayTester opt;
  rclcpp_lifecycle::State lstate;

  Fixture(
    const std::string & tag, const std::vector<std::pair<std::string, double>> & delay,
    const std::string & model = "DiffDrive")
  {
    node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("delay_node_" + tag);
    node->declare_parameter("controller_frequency", rclcpp::ParameterValue(20.0));
    node->declare_parameter("mppic.model_dt", rclcpp::ParameterValue(0.05));
    node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(20));
    node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(8));
    node->declare_parameter("mppic.motion_model", rclcpp::ParameterValue(model));
    node->declare_parameter("mppic.critics", rclcpp::ParameterValue(std::vector<std::string>{}));
    for (const auto & [name, value] : delay) {
      rcl_interfaces::msg::ParameterDescriptor d;
      d.read_only = true;
      node->declare_parameter("mppic." + name, rclcpp::ParameterValue(value), d);
    }
    costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
      "delay_costmap_" + tag, "", "delay_costmap_" + tag, true);
    costmap->set_parameter(rclcpp::Parameter("plugins", std::vector<std::string>{}));
    costmap->set_parameter(rclcpp::Parameter("footprint", std::string(
        "[[0.276,0.151],[0.276,-0.151],[-0.050,-0.151],[-0.050,0.151]]")));
    EXPECT_EQ(costmap->on_configure(lstate), nav2_util::CallbackReturn::SUCCESS);
    costmap->pause();
    costmap->getLayeredCostmap()->resizeMap(400, 400, 0.02, -4.0, -4.0);
    auto * grid = costmap->getCostmap();
    std::fill(grid->getCharMap(), grid->getCharMap() + 400 * 400, 0);
    params = std::make_unique<ParametersHandler>(node);
    opt.initialize(node, "mppic", costmap, params.get());
  }
  ~Fixture()
  {
    opt.shutdown();
    costmap->on_cleanup(lstate);
  }
};

// Deterministic, varied commands (no random generator: exact comparisons).
void fillCommands(models::State & s, size_t rows, size_t cols)
{
  s.reset(rows, cols);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      s.cvx(i, j) = 0.05f + 0.01f * static_cast<float>((i * 7 + j * 3) % 11);
      s.cwz(i, j) = -0.6f + 0.1f * static_cast<float>((i * 5 + j * 2) % 13);
    }
  }
  s.speed.linear.x = 0.12;
  s.speed.angular.z = 0.25;
}

}  // namespace

TEST(ActuationDelay, ParametersDefaultOffAndRounding)
{
  Fixture off("off", {});
  EXPECT_FALSE(off.opt.active());

  Fixture zeros("zeros", {{"vx_delay_s", 0.0}, {"vx_lag_s", 0.0}, {"wz_delay_s", 0.0},
      {"wz_lag_s", 0.0}});
  EXPECT_FALSE(zeros.opt.active());

  Fixture f10("f10", {{"wz_delay_s", 0.10}});
  EXPECT_TRUE(f10.opt.wzActive());
  EXPECT_FALSE(f10.opt.vxActive());
  EXPECT_EQ(f10.opt.wzSteps(), 2u);
  Fixture f15("f15", {{"wz_delay_s", 0.15}, {"wz_lag_s", 0.06}});
  EXPECT_EQ(f15.opt.wzSteps(), 3u);
  EXPECT_NEAR(f15.opt.wzAlpha(), 0.05f / 0.11f, 1e-6);
  Fixture f20("f20", {{"wz_delay_s", 0.20}});
  EXPECT_EQ(f20.opt.wzSteps(), 4u);

  // Lag only keeps the stock timing (2 steps with the shift); negative values are off.
  Fixture lag("lag", {{"vx_lag_s", 0.1}});
  EXPECT_TRUE(lag.opt.vxActive());
  EXPECT_EQ(lag.opt.vxSteps(), 2u);
  Fixture neg("neg", {{"wz_delay_s", -0.2}, {"vx_lag_s", -1.0}});
  EXPECT_FALSE(neg.opt.active());

  // Capped below the horizon (time_steps 20 -> 17 steps).
  Fixture cap("cap", {{"wz_delay_s", 5.0}});
  EXPECT_EQ(cap.opt.wzSteps(), 17u);
}

TEST(ActuationDelay, DefaultOffIsTheStockPropagation)
{
  Fixture f("stock", {});
  models::State a, b;
  fillCommands(a, 8, 20);
  fillCommands(b, 8, 20);
  f.opt.rollouts(a);
  f.opt.stock(b);
  EXPECT_EQ(a.vx, b.vx);
  EXPECT_EQ(a.wz, b.wz);
  EXPECT_EQ(a.cvx, b.cvx);
  EXPECT_EQ(a.cwz, b.cwz);
}

TEST(ActuationDelay, RolloutsReplayInFlightCommands)
{
  // wz delayed 3 steps, no lag; vx stock. With the shift, send index 0 is column 1.
  Fixture f("replay", {{"wz_delay_s", 0.15}});
  ASSERT_EQ(f.opt.wzSteps(), 3u);
  f.opt.push(0.1f, 0.5f);  // u_{t-2}
  f.opt.push(0.1f, 0.7f);  // u_{t-1}
  f.opt.sequence().wz.fill(0.7f);
  models::State s, stock;
  fillCommands(s, 8, 20);
  fillCommands(stock, 8, 20);
  f.opt.rollouts(s);
  f.opt.stock(stock);
  for (size_t i = 0; i < 8; ++i) {
    SCOPED_TRACE(i);
    EXPECT_FLOAT_EQ(s.wz(i, 0), 0.25f);  // measured
    EXPECT_FLOAT_EQ(s.wz(i, 1), 0.5f);   // u_{t-2}
    EXPECT_FLOAT_EQ(s.wz(i, 2), 0.7f);   // u_{t-1}
    EXPECT_FLOAT_EQ(s.wz(i, 3), s.cwz(i, 1));  // u_t, the command published this cycle
    EXPECT_FLOAT_EQ(s.wz(i, 4), s.cwz(i, 2));
    EXPECT_FLOAT_EQ(s.cwz(i, 0), 0.7f);  // slot 0 pinned to the published one: no noise
    // vx keeps the stock propagation
    for (size_t j = 0; j < 20; ++j) {
      EXPECT_FLOAT_EQ(s.vx(i, j), stock.vx(i, j));
    }
  }
  // The delayed turn rate differs from what the stock model would score.
  EXPECT_NE(s.wz, stock.wz);
}

TEST(ActuationDelay, LagFiltersAfterTheDelay)
{
  Fixture f("lagf", {{"wz_delay_s", 0.10}, {"wz_lag_s", 0.05}});
  ASSERT_EQ(f.opt.wzSteps(), 2u);
  const float a = f.opt.wzAlpha();
  ASSERT_NEAR(a, 0.5f, 1e-6);
  f.opt.push(0.1f, 0.4f);  // u_{t-1}
  models::State s;
  fillCommands(s, 2, 20);
  f.opt.rollouts(s);
  float w = 0.25f;
  w += a * (0.4f - w);
  EXPECT_FLOAT_EQ(s.wz(0, 1), w);
  w += a * (s.cwz(0, 1) - w);
  EXPECT_FLOAT_EQ(s.wz(0, 2), w);
}

TEST(ActuationDelay, FinalCheckForecastMatchesScorer)
{
  for (const std::string model : {"DiffDrive", "Ackermann"}) {
    SCOPED_TRACE(model);
    Fixture f("final_" + model, {{"vx_delay_s", 0.15}, {"vx_lag_s", 0.06},
        {"wz_delay_s", 0.20}, {"wz_lag_s", 0.06}}, model);
    ASSERT_TRUE(f.opt.active());
    const size_t n = f.opt.steps();
    f.opt.setPose(0.0, 0.0);
    f.opt.setSpeed(0.10f, 0.05f);
    f.opt.push(0.08f, 0.0f);
    f.opt.push(0.10f, 0.1f);
    f.opt.push(0.12f, 0.2f);
    auto & seq = f.opt.sequence();
    for (size_t j = 0; j < n; ++j) {
      seq.vx(j) = 0.12f + 0.004f * static_cast<float>(j);
      seq.wz(j) = 0.2f + 0.02f * static_cast<float>(j % 7);
    }
    seq.vx(0) = 0.12f;
    seq.wz(0) = 0.2f;  // slot 0 = the command published last cycle
    // One rollout equal to the mean, propagated and integrated as the scorer does.
    models::State s;
    s.reset(1, n);
    s.pose = f.opt.state().pose;
    s.speed = f.opt.state().speed;
    for (size_t j = 0; j < n; ++j) {
      s.cvx(0, j) = seq.vx(j);
      s.cwz(0, j) = seq.wz(j);
    }
    f.opt.rollouts(s);
    const auto scored = f.opt.integrate(s);

    DelayTester::CollisionReport report;
    ASSERT_TRUE(f.opt.finalForecast(report));
    ASSERT_EQ(report.forecast_x.size(), n + 1);
    for (size_t j = 0; j < n; ++j) {
      SCOPED_TRACE(j);
      EXPECT_NEAR(report.forecast_x[j], scored.x(0, j), 1e-5);
      EXPECT_NEAR(report.forecast_y[j], scored.y(0, j), 1e-5);
      EXPECT_NEAR(report.forecast_yaw[j], scored.yaws(0, j), 1e-5);
    }
  }
}

TEST(ActuationDelay, BufferKeptOnFallbackClearedOnResetAndIdleGap)
{
  Fixture f("buffer", {{"wz_delay_s", 0.20}});
  f.opt.push(0.1f, 0.1f);
  f.opt.push(0.1f, 0.2f);
  ASSERT_EQ(f.opt.inFlight(), 2u);
  // In-cycle retry: the commands were already sent and still act.
  EXPECT_TRUE(f.opt.retry(true));
  EXPECT_EQ(f.opt.inFlight(), 2u);
  // Within the gap: kept.
  f.opt.expire();
  EXPECT_EQ(f.opt.inFlight(), 2u);
  // Goal end / cancel (MPPIController::reset -> optimizer reset): cleared.
  f.opt.reset(false);
  EXPECT_EQ(f.opt.inFlight(), 0u);
  // Idle gap longer than 3 x model_dt on the node clock: cleared.
  f.opt.push(0.1f, 0.3f);
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  f.opt.expire();
  EXPECT_EQ(f.opt.inFlight(), 0u);
  // The buffer keeps only what the longest delay reads.
  for (int k = 0; k < 10; ++k) {f.opt.push(0.1f, 0.01f * k);}
  EXPECT_EQ(f.opt.inFlight(), 4u);
}

TEST(ActuationDelay, OffNeverBuffers)
{
  Fixture f("offbuf", {});
  f.opt.push(0.1f, 0.1f);
  EXPECT_EQ(f.opt.inFlight(), 0u);
}
