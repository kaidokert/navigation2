// Copyright 2026 Jetacker contributors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <thread>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "nav2_util/node_thread.hpp"

// A NodeThread really spins its node: a timer callback runs while it is alive.
TEST(NodeThread, spins_the_node_until_destroyed)
{
  auto node = std::make_shared<rclcpp::Node>("node_thread_spins");
  std::atomic<int> ticks{0};
  auto timer = node->create_wall_timer(std::chrono::milliseconds(1), [&ticks]() {++ticks;});
  {
    nav2_util::NodeThread thread(node->get_node_base_interface());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (ticks.load() < 3 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  EXPECT_GE(ticks.load(), 3);
  const int after_teardown = ticks.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(ticks.load(), after_teardown) << "the node kept spinning after teardown";
}

// A NodeThread destroyed right after construction can cancel its executor before the thread
// reaches spin(). That cancel was lost and the destructor's join() waited forever. Destroy many
// NodeThreads immediately, through both constructors; each teardown must finish promptly.
// Re-adding the same node to the next NodeThread's executor also requires the previous thread to
// have finished (removed the node). The loop runs on its own thread so that a hang fails this
// test instead of the whole binary's timeout.
TEST(NodeThread, destroyed_immediately_after_construction_does_not_hang)
{
  auto node = std::make_shared<rclcpp::Node>("node_thread_immediate_teardown");
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> finished = done->get_future();
  std::thread teardowns(
    [node, done]() {
      for (int i = 0; i < 500; ++i) {
        {
          nav2_util::NodeThread by_node(node->get_node_base_interface());
        }
        {
          auto executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
          nav2_util::NodeThread by_executor(executor, "node-thread-test");
        }
      }
      done->set_value();
    });
  if (finished.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
    // A hung teardown can't be joined: report and leave without running destructors.
    ADD_FAILURE() << "a NodeThread destructor hung: its cancel() was lost before spin() started";
    std::fflush(stdout);
    std::_Exit(1);
  }
  teardowns.join();
}

// An executor whose spin() waits at a gate that only the first cancel() opens, so that cancel()
// always lands before spin() begins.
class GatedExecutor : public rclcpp::executors::SingleThreadedExecutor
{
public:
  void spin() override
  {
    while (!open_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    rclcpp::executors::SingleThreadedExecutor::spin();
  }

  void cancel() override
  {
    rclcpp::executors::SingleThreadedExecutor::cancel();
    if (!open_.load()) {
      ++cancels_before_spin_;
      open_.store(true);
    }
  }

  int cancels_before_spin() const {return cancels_before_spin_.load();}

private:
  std::atomic<bool> open_{false};
  std::atomic<int> cancels_before_spin_{0};
};

// Deterministic version of the race above: the thread is held before spin() until the
// destructor's first cancel() has run, so a single cancel() is lost here every time.
TEST(NodeThread, cancel_before_spin_starts_does_not_hang)
{
  auto executor = std::make_shared<GatedExecutor>();
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> finished = done->get_future();
  std::thread teardown(
    [executor, done]() {
      {
        nav2_util::NodeThread thread(executor, "node-thread-gated");
      }
      done->set_value();
    });
  if (finished.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    ADD_FAILURE() << "the NodeThread destructor hung: its cancel() before spin() was lost";
    std::fflush(stdout);
    std::_Exit(1);
  }
  teardown.join();
  EXPECT_EQ(executor->cancels_before_spin(), 1);
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(0, nullptr);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
