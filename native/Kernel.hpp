#pragma once
namespace envdraft {
// Only while building the command graph of a single request's target.
enum class Kernel { Stock, Shuffle, Direct, Packed };
inline thread_local Kernel kernel = Kernel::Stock;
struct Scope {
  Kernel saved = kernel;
  explicit Scope(Kernel choice) { kernel = choice; }
  ~Scope() { kernel = saved; }
};
} // namespace envdraft
