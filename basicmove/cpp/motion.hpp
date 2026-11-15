#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace basicmove {
constexpr std::size_t dof = 7;
constexpr double dt = 0.001;
using Joints = std::array<double, dof>;
using Limits = std::array<std::array<double, 2>, dof>;

inline void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

inline double number(const std::string& text) {
  std::size_t used = 0;
  const double result = std::stod(text, &used);
  require(used == text.size() && std::isfinite(result), "Expected a finite number: " + text);
  return result;
}

struct Sample {
  Joints q{}, dq{}, ddq{};
};

// A rest-to-rest, C2 quintic segment. Bounds here are conservative DEMO caps,
// not AR5 specifications. Joint-space bounds do not check collisions or load.
struct Plan {
  Joints start{}, goal{};
  unsigned steps = 0;
  double duration() const { return steps * dt; }

  Sample at(unsigned tick) const {
    const double t = std::min(tick, steps) * dt;
    const double u = t / duration();
    const double h = u*u*u * (10.0 + u * (-15.0 + 6.0*u));
    const double dh = 30.0*u*u*(1.0-u)*(1.0-u) / duration();
    const double ddh = 60.0*u*(1.0-u)*(1.0-2.0*u) / (duration()*duration());
    Sample result;
    for (std::size_t i = 0; i < dof; ++i) {
      result.q[i] = start[i] + (goal[i]-start[i])*h;
      result.dq[i] = (goal[i]-start[i])*dh;
      result.ddq[i] = (goal[i]-start[i])*ddh;
      if (tick == 0) result.q[i] = start[i];
      if (tick >= steps) result.q[i] = goal[i];
    }
    return result;
  }
};

inline Plan make_plan(const Joints& start, const Limits& limits, unsigned joint,
                      double delta, double seconds) {
  require(joint >= 1 && joint <= dof, "joint must be in [1,7]");
  require(std::isfinite(delta) && std::abs(delta) > 0 && std::abs(delta) <= 0.02,
          "demo delta must satisfy 0 < abs(delta_rad) <= 0.02");
  require(std::isfinite(seconds) && seconds >= 2 && seconds <= 30,
          "demo duration must be in [2,30] seconds");
  Plan plan{start, start, static_cast<unsigned>(std::ceil(seconds / dt - 1e-9))};
  plan.goal[joint-1] += delta;
  for (std::size_t i = 0; i < dof; ++i) {
    const auto lo = limits[i][0], hi = limits[i][1];
    require(std::isfinite(start[i]) && std::isfinite(lo) && std::isfinite(hi) && lo < hi,
            "Invalid joint state or soft limits");
    require(start[i] >= lo+0.01 && start[i] <= hi-0.01 &&
            plan.goal[i] >= lo+0.01 && plan.goal[i] <= hi-0.01,
            "Start/goal must be at least 0.01 rad inside all controller soft limits");
  }
  return plan;
}
}  // namespace basicmove
