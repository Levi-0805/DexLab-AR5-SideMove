#include "motion.hpp"
#include <iostream>
#include <limits>

using namespace basicmove;
void check(bool condition) { require(condition, "motion test failed"); }
template<class F> void rejects(F f) {
  bool threw = false;
  try { f(); } catch (const std::exception&) { threw = true; }
  check(threw);
}
int main() {
  try {
    Limits bounds;
    for (auto& b : bounds) b = {-1, 1};
    Joints initial{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7};
    for (double delta : {0.02, -0.02}) {
      const auto p = make_plan(initial, bounds, 7, delta, 2.0002);
      check(p.steps == 2001);
      check(p.at(0).q == initial && p.at(p.steps).q == p.goal);
      double previous = initial[6];
      for (unsigned tick = 0; tick <= p.steps; ++tick) {
        auto s = p.at(tick);
        check((s.q[6]-previous)*delta >= -1e-14);
        check(std::abs(s.dq[6]) <= 0.02 && std::abs(s.ddq[6]) <= 0.05);
        for (unsigned i = 0; i < 6; ++i) check(s.q[i] == initial[i]);
        previous = s.q[6];
      }
      check(p.at(0).dq[6] == 0 && p.at(p.steps).dq[6] == 0);
      check(p.at(0).ddq[6] == 0 && p.at(p.steps).ddq[6] == 0);
      check(p.at(p.steps+10).q == p.goal);
    }
    for (double bad : {0.0, 0.021, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
      rejects([&]{ make_plan(initial, bounds, 7, bad, 4); });
    }
    rejects([&]{ make_plan(initial, bounds, 0, .01, 4); });
    rejects([&]{ make_plan(initial, bounds, 8, .01, 4); });
    rejects([&]{ make_plan(initial, bounds, 7, .01, 1.9); });
    auto near_limit = initial; near_limit[6] = .985;
    rejects([&]{ make_plan(near_limit, bounds, 7, .01, 4); });
    auto bad_state = initial; bad_state[2] = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ make_plan(bad_state, bounds, 7, .01, 4); });
    auto bad_limits = bounds; bad_limits[2] = {1, -1};
    rejects([&]{ make_plan(initial, bad_limits, 7, .01, 4); });
    rejects([]{ number("nan"); });
    rejects([]{ number("1oops"); });
    std::cout << "Motion endpoints, untouched joints, signed paths, speed/acceleration and input bounds passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
