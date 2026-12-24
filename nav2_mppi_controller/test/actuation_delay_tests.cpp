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

// Actuation-delay model (FollowPath.{vx,wz}_{delay,lag}_s): default off is the stock path
// (checked against a reference copy of the 7619b76e propagation), rollouts replay the
// commands still in flight and limit candidates from the last sent command, the published
// command is limited the same way, the final check propagates it exactly like the scorer, and
// the in-flight buffer survives a fallback retry but not a reset or an idle gap.

#include <algorithm>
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
  float vxAlpha() const {return vx_delay_.alpha;}
  float wzAlpha() const {return wz_delay_.alpha;}
  bool shifting() const {return settings_.shift_control_sequence;}
  size_t inFlight() const {return in_flight_.size();}
  void push(float vx, float wz) {pushInFlight(vx, wz);}
  void queue(float vx, float wz) {queueInFlight(vx, wz);}
  void commit() {commitInFlight();}
  void expire() {expireInFlight();}
  bool retry(bool fail) {return fallback(fail);}
  void constrain() {applyControlSequenceConstraints();}
  float publishedWz() {return static_cast<float>(getControlFromSequenceAsTwist(builtin_interfaces::msg::Time()).twist.angular.z);}
  float publishedVx() {return static_cast<float>(getControlFromSequenceAsTwist(builtin_interfaces::msg::Time()).twist.linear.x);}
  const models::ControlConstraints & limits() const {return settings_.constraints;}
  float dt() const {return settings_.model_dt;}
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
    const std::string & model = "DiffDrive", double frequency = 20.0, int time_steps = 20)
  {
    node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("delay_node_" + tag);
    node->declare_parameter("controller_frequency", rclcpp::ParameterValue(frequency));
    node->declare_parameter("mppic.model_dt", rclcpp::ParameterValue(0.05));
    node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(time_steps));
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
        "[[0.276,0.135],[0.276,-0.135],[-0.050,-0.135],[-0.050,0.135]]")));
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

// Reference copy of the stock propagation at 7619b76e (MotionModel::predict after the initial
// velocities, then the Ackermann cone on state.wz columns 1+), independent of the code under test.
void referenceStock(models::State & s, const models::ControlConstraints & c, float dt, float r_min)
{
  const float max_dvx = dt * c.ax_max, min_dvx = dt * c.ax_min, max_dwz = dt * c.az_max;
  for (size_t i = 0; i != s.vx.shape(0); ++i) {
    s.vx(i, 0) = static_cast<float>(s.speed.linear.x);
    s.wz(i, 0) = static_cast<float>(s.speed.angular.z);
    s.vy(i, 0) = static_cast<float>(s.speed.linear.y);
    float vx_last = s.vx(i, 0), wz_last = s.wz(i, 0);
    for (size_t j = 1; j != s.vx.shape(1); ++j) {
      float & cv = s.cvx(i, j - 1);
      cv = vx_last > 0 ? std::clamp(cv, vx_last + min_dvx, vx_last + max_dvx) :
        std::clamp(cv, vx_last - max_dvx, vx_last - min_dvx);
      s.vx(i, j) = cv;
      vx_last = cv;
      float & cw = s.cwz(i, j - 1);
      cw = std::clamp(cw, wz_last - max_dwz, wz_last + max_dwz);
      s.wz(i, j) = cw;
      wz_last = cw;
    }
    if (r_min > 0.0f) {
      for (size_t j = 1; j != s.vx.shape(1); ++j) {
        const float v = s.vx(i, j), w = s.wz(i, j);
        if (std::fabs(v) / std::fabs(w) < r_min) {
          s.wz(i, j) = (w > 0 ? 1.0f : (w < 0 ? -1.0f : 0.0f)) * std::fabs(v) / r_min;
        }
      }
    }
  }
}

}  // namespace

TEST(ActuationDelay, ParametersDefaultOffAndRounding)
{
  Fixture off("off", {});
  EXPECT_FALSE(off.opt.active());

  Fixture zeros("zeros", {{"vx_delay_s", 0.0}, {"vx_lag_s", 0.0}, {"wz_delay_s", 0.0},
      {"wz_lag_s", 0.0}});
  EXPECT_FALSE(zeros.opt.active());
  EXPECT_FALSE(zeros.opt.vxActive());

  // One channel delayed: the other rides the same path at the stock timing, no lag.
  Fixture f10("f10", {{"wz_delay_s", 0.10}});
  EXPECT_TRUE(f10.opt.wzActive());
  EXPECT_TRUE(f10.opt.vxActive());
  EXPECT_EQ(f10.opt.wzSteps(), 2u);
  EXPECT_EQ(f10.opt.vxSteps(), 2u);
  EXPECT_FLOAT_EQ(f10.opt.vxAlpha(), 1.0f);
  Fixture f15("f15", {{"wz_delay_s", 0.15}, {"wz_lag_s", 0.06}});
  EXPECT_EQ(f15.opt.wzSteps(), 3u);
  EXPECT_NEAR(f15.opt.wzAlpha(), 0.05f / 0.11f, 1e-6);
  Fixture f20("f20", {{"wz_delay_s", 0.20}});
  EXPECT_EQ(f20.opt.wzSteps(), 4u);
  Fixture vx12("vx12", {{"vx_delay_s", 0.12}, {"vx_lag_s", 0.13}});
  EXPECT_EQ(vx12.opt.vxSteps(), 2u);  // lround(2.4)
  EXPECT_EQ(vx12.opt.wzSteps(), 2u);

  // Lag only keeps the stock timing (2 steps with the shift); negative values are off.
  Fixture lag("lag", {{"vx_lag_s", 0.1}});
  EXPECT_TRUE(lag.opt.vxActive());
  EXPECT_EQ(lag.opt.vxSteps(), 2u);
  Fixture neg("neg", {{"wz_delay_s", -0.2}, {"vx_lag_s", -1.0}});
  EXPECT_FALSE(neg.opt.active());

  // Capped below the horizon (time_steps 20 -> 17 steps).
  Fixture cap("cap", {{"wz_delay_s", 5.0}});
  EXPECT_EQ(cap.opt.wzSteps(), 17u);

  // Off without the control-sequence shift (controller period below model_dt) and with a
  // horizon too short to hold a delay.
  Fixture noshift("noshift", {{"wz_delay_s", 0.20}}, "DiffDrive", 40.0);
  EXPECT_FALSE(noshift.opt.shifting());
  EXPECT_FALSE(noshift.opt.active());
  Fixture shortn("shortn", {{"wz_delay_s", 0.20}}, "DiffDrive", 20.0, 3);
  EXPECT_FALSE(shortn.opt.active());
}

TEST(ActuationDelay, DefaultOffIsTheStockPropagation)
{
  for (const std::string model : {"DiffDrive", "Ackermann"}) {
    SCOPED_TRACE(model);
    Fixture f("stock_" + model, {}, model);
    const float r_min = model == "Ackermann" ? 0.2f : 0.0f;  // AckermannConstraints default
    // Rollouts.
    models::State a, b;
    fillCommands(a, 8, 20);
    fillCommands(b, 8, 20);
    f.opt.rollouts(a);
    referenceStock(b, f.opt.limits(), f.opt.dt(), r_min);
    EXPECT_EQ(a.vx, b.vx);
    EXPECT_EQ(a.wz, b.wz);
    EXPECT_EQ(a.cvx, b.cvx);
    EXPECT_EQ(a.cwz, b.cwz);

    // Final check: forecast of the shifted sequence, stock propagation, integrated.
    const size_t n = f.opt.steps();
    f.opt.setPose(0.0, 0.0);
    f.opt.setSpeed(0.10f, 0.05f);
    auto & seq = f.opt.sequence();
    for (size_t j = 0; j < n; ++j) {
      seq.vx(j) = 0.10f + 0.005f * static_cast<float>(j);
      seq.wz(j) = 0.05f + 0.03f * static_cast<float>(j % 5);
    }
    models::State r;
    r.reset(1, n + 1);
    r.pose = f.opt.state().pose;
    r.speed = f.opt.state().speed;
    for (size_t j = 0; j <= n; ++j) {
      const size_t k = std::min(j + 1, n - 1);
      r.cvx(0, j) = seq.vx(k);
      r.cwz(0, j) = seq.wz(k);
    }
    referenceStock(r, f.opt.limits(), f.opt.dt(), r_min);
    const auto ref = f.opt.integrate(r);
    DelayTester::CollisionReport report;
    ASSERT_TRUE(f.opt.finalForecast(report));
    ASSERT_EQ(report.forecast_x.size(), n + 1);
    for (size_t j = 0; j <= n; ++j) {
      SCOPED_TRACE(j);
      EXPECT_FLOAT_EQ(report.forecast_x[j], ref.x(0, j));
      EXPECT_FLOAT_EQ(report.forecast_y[j], ref.y(0, j));
      EXPECT_FLOAT_EQ(report.forecast_yaw[j], ref.yaws(0, j));
    }
  }
}

TEST(ActuationDelay, RolloutsReplayInFlightAndLimitFromLastSent)
{
  // wz delayed 3 steps, no lag; vx at the stock timing (2 steps) on the same path.
  Fixture f("replay", {{"wz_delay_s", 0.15}});
  ASSERT_EQ(f.opt.wzSteps(), 3u);
  const float dwz = f.opt.dt() * f.opt.limits().az_max;
  const float dvx = f.opt.dt() * f.opt.limits().ax_max;
  f.opt.push(0.10f, 0.5f);  // u_{t-2}
  f.opt.push(0.11f, 0.7f);  // u_{t-1}
  f.opt.sequence().wz.fill(0.3f);  // a stale slot 0: the rollouts must not use it
  f.opt.sequence().vx.fill(0.0f);
  models::State s;
  fillCommands(s, 8, 20);
  for (size_t i = 0; i < 8; ++i) {
    s.cwz(i, 1) = 3.0f;   // u_t far beyond one step of az_max from u_{t-1}
    s.cvx(i, 1) = 0.40f;  // likewise for ax_max
  }
  f.opt.rollouts(s);
  for (size_t i = 0; i < 8; ++i) {
    SCOPED_TRACE(i);
    EXPECT_FLOAT_EQ(s.cwz(i, 0), 0.7f);   // slot 0 pinned to the last sent command
    EXPECT_FLOAT_EQ(s.cvx(i, 0), 0.11f);
    EXPECT_FLOAT_EQ(s.wz(i, 0), 0.25f);   // measured
    EXPECT_FLOAT_EQ(s.wz(i, 1), 0.5f);    // u_{t-2}
    EXPECT_FLOAT_EQ(s.wz(i, 2), 0.7f);    // u_{t-1}
    EXPECT_FLOAT_EQ(s.wz(i, 3), 0.7f + dwz);  // u_t, limited from u_{t-1}
    EXPECT_FLOAT_EQ(s.cwz(i, 1), 0.7f + dwz);
    EXPECT_FLOAT_EQ(s.vx(i, 0), 0.12f);   // measured
    EXPECT_FLOAT_EQ(s.vx(i, 1), 0.11f);   // u_{t-1} (stock timing: 2 steps)
    EXPECT_FLOAT_EQ(s.vx(i, 2), 0.11f + dvx);  // u_t, limited from u_{t-1}
  }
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
  s.cwz(0, 1) = 0.45f;  // u_t, inside one az_max step of u_{t-1}
  s.cwz(0, 2) = 0.50f;
  f.opt.rollouts(s);
  float w = 0.25f;
  w += a * (0.4f - w);
  EXPECT_FLOAT_EQ(s.wz(0, 1), w);
  w += a * (0.45f - w);
  EXPECT_FLOAT_EQ(s.wz(0, 2), w);
  w += a * (0.50f - w);
  EXPECT_FLOAT_EQ(s.wz(0, 3), w);
}

TEST(ActuationDelay, PublishedCommandIsLimitedFromLastSentAfterRetry)
{
  Fixture f("publish", {{"wz_delay_s", 0.20}, {"wz_lag_s", 0.06}});
  ASSERT_TRUE(f.opt.active());
  const float dwz = f.opt.dt() * f.opt.limits().az_max;
  f.opt.setSpeed(0.10f, 0.6f);
  f.opt.push(0.10f, 0.7f);
  // In-cycle retry: the sequence is zeroed, the in-flight commands are kept.
  EXPECT_TRUE(f.opt.retry(true));
  auto & seq = f.opt.sequence();
  ASSERT_FLOAT_EQ(seq.wz(0), 0.0f);
  seq.wz.fill(0.0f);
  seq.vx.fill(0.10f);
  f.opt.constrain();
  EXPECT_FLOAT_EQ(seq.wz(0), 0.7f);
  // What is published is one az_max step from the last sent command, as the rollouts assumed.
  EXPECT_FLOAT_EQ(f.opt.publishedWz(), 0.7f - dwz);
}

TEST(ActuationDelay, FinalCheckForecastMatchesScorer)
{
  const std::vector<std::vector<std::pair<std::string, double>>> cases = {
    {{"wz_delay_s", 0.20}},
    {{"vx_delay_s", 0.12}, {"vx_lag_s", 0.13}},
    {{"vx_delay_s", 0.15}, {"vx_lag_s", 0.06}, {"wz_delay_s", 0.20}, {"wz_lag_s", 0.06}}};
  int c = 0;
  for (const auto & delay : cases) {
    for (const std::string model : {"DiffDrive", "Ackermann"}) {
      SCOPED_TRACE(model + " case " + std::to_string(c));
      Fixture f("final_" + model + std::to_string(c), delay, model);
      ASSERT_TRUE(f.opt.active());
      const size_t n = f.opt.steps();
      f.opt.setPose(0.0, 0.0);
      f.opt.setSpeed(0.10f, 0.05f);
      f.opt.push(0.08f, 0.0f);
      f.opt.push(0.10f, 0.1f);
      f.opt.push(0.12f, 0.2f);
      auto & seq = f.opt.sequence();
      for (size_t j = 0; j < n; ++j) {  // steps large enough that the limits bind
        seq.vx(j) = 0.30f + 0.03f * static_cast<float>(j % 4);  // the Ackermann cone (r 0.2) never binds
        seq.wz(j) = -0.4f + 0.35f * static_cast<float>(j % 5);
      }
      seq.vx(0) = 0.3f;  // a stale slot 0
      seq.wz(0) = -0.5f;
      f.opt.constrain();  // as getValidatedControlFromSequenceAsTwist does before the check
      // One rollout equal to the published mean, propagated and integrated as the scorer does.
      models::State s;
      s.reset(1, n);
      s.pose = f.opt.state().pose;
      s.speed = f.opt.state().speed;
      for (size_t j = 0; j < n; ++j) {
        s.cvx(0, j) = seq.vx(j);
        s.cwz(0, j) = seq.wz(j);
      }
      f.opt.rollouts(s);
      // The rollout limits change nothing in a sequence already limited from the last sent one.
      for (size_t j = 0; j < n; ++j) {
        EXPECT_FLOAT_EQ(s.cvx(0, j), seq.vx(j));
        EXPECT_FLOAT_EQ(s.cwz(0, j), seq.wz(j));
      }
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
    ++c;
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
  // This cycle's command enters the buffer only when committed (after the trace).
  f.opt.queue(0.1f, 0.25f);
  EXPECT_EQ(f.opt.inFlight(), 2u);
  f.opt.commit();
  EXPECT_EQ(f.opt.inFlight(), 3u);
  f.opt.commit();  // nothing queued: no change
  EXPECT_EQ(f.opt.inFlight(), 3u);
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
  f.opt.queue(0.1f, 0.1f);
  f.opt.commit();
  EXPECT_EQ(f.opt.inFlight(), 0u);
}
