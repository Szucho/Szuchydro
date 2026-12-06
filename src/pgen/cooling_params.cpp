#include "pgen/pgen.hpp"
#include <cmath>
#include <stdexcept>

//TODO: find a better solution to this script (maybe redo implementation) for now it works

//a single or broken power-law cooling function from the cool_* keys (see pgen.hpp)
void PowerLawCoolingFromParams(const SimParams& par, ProblemHooks& hooks){
  const auto& s = par.store;
  if(!s.has("cool_lambda0")) return;
  const Real l0 = s.get_real("cool_lambda0");
  const Real a1 = s.get_real("cool_alpha", 0.0);
  const Real tf = s.get_real("cool_tfloor");
  if(l0 < 0.0) throw std::runtime_error("Parameter error: cool_lambda0 must be >= 0");
  if(tf <= 0.0) throw std::runtime_error("Parameter error: cool_tfloor must be > 0");
  if(l0 == 0.0) return;
  const bool broken = s.has("cool_tbreak");
  const Real tb = broken ? s.get_real("cool_tbreak") : 0.0;
  const Real a2 = broken ? s.get_real("cool_alpha2") : a1;
  if(broken && tb <= tf)
    throw std::runtime_error("Parameter error: cool_tbreak must be > cool_tfloor");
  //the table: floor, (break), one point above; the last power law continues beyond it
  hooks.cooling.T = broken ? std::vector<Real>{tf, tb, 10.0*tb} : std::vector<Real>{tf, 10.0*tf};
  hooks.cooling.lambda = [l0, a1, a2, tb, broken](Real T){
    if(!broken || T <= tb) return l0*std::pow(T, a1);
    return l0*std::pow(tb, a1)*std::pow(T/tb, a2);
  };
}
