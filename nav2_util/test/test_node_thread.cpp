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

#include <chrono>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <thread>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "nav2_util/node_thread.hpp"

// A NodeThread destroyed right after construction can cancel its executor before the thread
// reaches spin(). That cancel was lost and the destructor's join() waited forever. Destroy many
// NodeThreads immediately, through both constructors; each teardown must finish promptly.
// The loop runs on its own thread so a hang fails this test instead of the whole binary's timeout.
TEST(NodeThread, destroyed_immediately_after_construction_does_not_hang)
{
  auto node = std::make_shared<rclcpp::Node>("node_thread_immediate_teardown");
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> finished = done->get_future();
  // Detached, holding only shared state: a hung teardown must not block this test's exit.
  std::thread(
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
    }).detach();
  ASSERT_EQ(finished.wait_for(std::chrono::seconds(30)), std::future_status::ready)
    << "a NodeThread destructor hung: its cancel() was lost before spin() started";
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(0, nullptr);
  const int result = RUN_ALL_TESTS();
  if (result != 0) {
    // A hung teardown thread can't be joined; leave without running destructors.
    std::_Exit(result);
  }
  rclcpp::shutdown();
  return result;
}
