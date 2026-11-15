#include "motion.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  try {
    double delta = 0.01, seconds = 4;
    std::string csv;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--help") {
        std::cout << "trajectory_preview [--delta-rad 0.01] [--duration-s 4] [--csv PATH]\n"
                     "Offline relative displacement only; no SDK or robot connection.\n";
        return 0;
      }
      basicmove::require(i+1 < argc, "Missing argument value");
      const std::string value = argv[++i];
      if (arg == "--delta-rad") delta = basicmove::number(value);
      else if (arg == "--duration-s") seconds = basicmove::number(value);
      else if (arg == "--csv") csv = value;
      else throw std::runtime_error("Unknown option: " + arg);
    }
    basicmove::Limits synthetic_limits;
    for (auto& bound : synthetic_limits) bound = {-10, 10};
    const auto plan = basicmove::make_plan({}, synthetic_limits, 1, delta, seconds);
    const double T = plan.duration(), d = std::abs(delta);
    std::cout << std::setprecision(10)
              << "OFFLINE relative displacement; synthetic limits; no hardware validation\n"
              << "duration_s=" << T << " samples=" << plan.steps+1 << '\n'
              << "peak_velocity_rad_s=" << 1.875*d/T << '\n'
              << "peak_acceleration_rad_s2=" << (10*std::sqrt(3)/3)*d/(T*T) << '\n'
              << "peak_jerk_rad_s3=" << 60*d/(T*T*T) << '\n';
    if (!csv.empty()) {
      std::ofstream out(csv);
      basicmove::require(bool(out), "Cannot open CSV: " + csv);
      out << "time_s,offset_rad,velocity_rad_s,acceleration_rad_s2\n" << std::setprecision(12);
      for (unsigned k = 0; k <= plan.steps; ++k) {
        const auto s = plan.at(k);
        out << k*basicmove::dt << ',' << s.q[0] << ',' << s.dq[0] << ',' << s.ddq[0] << '\n';
      }
      out.close();
      basicmove::require(bool(out), "CSV write failed");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
