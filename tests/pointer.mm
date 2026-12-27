// Independent scalar best-first search versus the compiled Metal scorer.
#include "../native/Expert.hpp"
#include "metal/abi/Sampling.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

struct float4 {
  float v[4];
  constexpr float4(float a, float b, float c, float d) : v{a, b, c, d} {}
};
#define constant constexpr
#include "../native/Pointer.inc"
#undef constant

struct Node {
  uint32_t token, choice, parent, depth, ancestors;
  float score, q, cap;
};
constexpr size_t base = 7 * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * 16;
struct Fixture {
  envdraft::PointerHistory window{};
  DraftTreeParams p{};
  uint32_t ids[112];
  float unary[112], edge[base + 7 * 256]{};
};

static float residual(std::array<float, 15> x) {
  float v = 0;
  for (int i = 0; i < 32; ++i) {
    float a = kPtrB[i / 4].v[i % 4];
    for (int j = 0; j < 15; ++j)
      a += x[j] * kPtrW[j * 8 + i / 4].v[i % 4];
    v += std::tanh(a) * kPtrOut[i / 4].v[i % 4];
  }
  return v;
}

static std::vector<Node> reference(const Fixture &f) {
  const auto &p = f.p;
  const auto &w = f.window;
  std::vector<Node> tree{{p.anchor[0], 0, SPLASH_TREE_ROOT, 0, 1, 1, 1, 1}},
      open;
  for (uint32_t row = 0; row < 7; ++row) {
    const auto source = tree[row];
    const auto d = source.depth;
    std::vector<uint32_t> h(w.ids.begin(), w.ids.begin() + w.count), path;
    for (auto n = row; n != SPLASH_TREE_ROOT; n = tree[n].parent)
      path.push_back(tree[n].token);
    h.insert(h.end(), path.rbegin(), path.rend());
    const auto n = h.size();
    float maxLen = 0, top = -INFINITY, umax = -INFINITY;
    std::array<float, 16> logits{};
    std::array<std::array<float, 15>, 16> features{};
    for (uint32_t i = 0; i < 16; ++i) {
      const auto at = d * 16 + i;
      const auto token = f.ids[at];
      float length = 0, alternatives = 0, freq = 0, dist = 0, local = 0;
      for (size_t k : {8, 6, 4, 3, 2, 1}) {
        if (k >= n)
          continue;
        size_t hits = 0;
        for (size_t pos = k; pos < n; ++pos) {
          if (!std::equal(h.end() - k, h.end(), h.begin() + pos - k))
            continue;
          ++hits;
          if (h[pos] != token)
            continue;
          ++freq;
          dist = n - pos;
          local = pos >= w.prompt;
        }
        if (freq) {
          length = k;
          alternatives = 1 + hits - freq;
          break;
        }
      }
      const float e = f.edge[base + (d * 16 + source.choice) * 16 + i];
      logits[i] = f.unary[at] + e;
      umax = std::max(umax, f.unary[at]);
      top = std::max(top, logits[i]);
      maxLen = std::max(maxLen, length);
      features[i] = {0,
                     0,
                     e / 5,
                     1,
                     length / 4,
                     float(length > 0),
                     float(length >= 2),
                     float(length >= 4),
                     float(alternatives == 1),
                     std::log1p(freq) / 3,
                     std::log1p(alternatives) / 3,
                     std::log1p(dist) / 6,
                     local,
                     float(d) / 15,
                     0};
    }
    for (uint32_t i = 0; i < 16; ++i) {
      auto &x = features[i];
      x[0] = std::clamp(logits[i] - top, -24.f, 24.f) / 5;
      x[1] = std::clamp(f.unary[d * 16 + i] - umax, -24.f, 24.f) / 5;
      x[14] = maxLen / 4;
      logits[i] += residual(x);
    }
    std::array<uint32_t, 16> order;
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return logits[a] > logits[b]; });
    const auto best = logits[order[0]];
    float sum = 0, cap = 1;
    for (auto v : logits)
      sum += std::exp(v - best);
    for (uint32_t j = 0; j < p.children[0]; ++j) {
      const uint32_t i = order[j], token = f.ids[d * 16 + i];
      const float q = std::exp(logits[i] - best) / sum;
      if (!(q > 0))
        break;
      const float z = std::clamp(q, 1.e-6f, 1.f - 1.e-6f);
      const float calibrated =
          1 / (1 + std::exp(-p.slope[0] * std::log(z / (1 - z)) -
                            p.intercept[0][d]));
      const float own = std::min(cap, calibrated);
      if (!std::count(std::begin(p.stop_tokens), std::end(p.stop_tokens),
                      token))
        open.push_back({token, i, row, d + 1, source.ancestors,
                        source.score * own, q, cap});
      cap -= own;
    }
    if (open.empty())
      break;
    auto it = std::max_element(open.begin(), open.end(), [](Node a, Node b) {
      return a.score < b.score;
    });
    it->ancestors |= 1u << tree.size();
    tree.push_back(*it);
    open.erase(it);
  }
  return tree;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *error = nil;
    auto lib = [device
        newLibraryWithURL:[NSURL
                              fileURLWithPath:[NSString
                                                  stringWithUTF8String:argv[1]]]
                    error:&error];
    auto fn = [lib newFunctionWithName:@"envdraft_pointer"];
    auto kernel =
        fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!kernel || !queue) {
      NSLog(@"%@", error);
      return 2;
    }
    std::mt19937 rng(302);
    std::uniform_real_distribution<float> prob(-3.f, 3.f);
    unsigned count = 0, branches = 0;
    for (uint32_t trial = 0; trial < 128; ++trial)
      @autoreleasepool {
        Fixture f{};
        auto &p = f.p;
        p.positions = p.depth[0] = 7;
        p.children[0] = 4;
        p.anchor[0] = 8;
        p.lanes = 1;
        p.slope[0] = 0.7f;
        std::fill_n(p.stop_tokens, 4, SPLASH_NO_TOKEN);
        for (int i = 0; i < 7; ++i)
          p.intercept[0][i] = i ? -0.55f : 0;
        f.window.count = trial < 10 ? trial : trial % 2 ? 1022 : rng() % 1023;
        f.window.prompt = f.window.count / 2;
        for (auto &v : f.window.ids)
          v = trial % 9 == 0 ? 8 : 3 + rng() % 17;
        for (size_t i = 0; i < 112; ++i) {
          f.ids[i] = 3 + (i % 16);
          f.unary[i] = trial == 0 ? 0 : prob(rng);
        }
        for (auto &e : f.edge)
          e = trial == 0 ? 0 : prob(rng);
        if (trial % 5 == 1) {
          p.stop_tokens[0] = 3;
          f.unary[0] = 20;
        }
        if (trial == 1)
          p.children[0] = 1;
        auto expected = reference(f);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kernel];
        auto input = [&](auto &src, unsigned i) {
          auto b = [device newBufferWithBytes:&src
                                       length:sizeof(src)
                                      options:MTLResourceStorageModeShared];
          [enc setBuffer:b offset:0 atIndex:i];
        };
        input(f.ids, 0);
        input(f.unary, 1);
        input(f.edge, 2);
        id<MTLBuffer> out[5];
        for (int i = 0; i < 5; ++i) {
          out[i] = [device newBufferWithLength:128
                                       options:MTLResourceStorageModeShared];
          [enc setBuffer:out[i] offset:0 atIndex:3 + i];
        }
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc setBytes:&f.window length:sizeof(f.window) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error ||
            *static_cast<uint32_t *>(out[3].contents) != expected.size()) {
          NSLog(@"trial %u count mismatch or error %@", trial, cb.error);
          return 1;
        }
        for (unsigned i = 0; i < expected.size(); ++i) {
          const auto &x = expected[i];
          const auto r = static_cast<SplashTreeRow *>(out[1].contents)[i];
          const auto v = static_cast<float *>(out[2].contents) + 2 * i;
          auto match = [](float a, float b) {
            return std::abs(a - b) < 2.e-5f;
          };
          if (static_cast<uint32_t *>(out[0].contents)[i] != x.token ||
              r.depth != x.depth || r.parent != x.parent ||
              r.ancestors != x.ancestors || !match(v[0], x.q) ||
              !match(v[1], x.score) ||
              !match(static_cast<float *>(out[4].contents)[i], x.cap)) {
            std::fprintf(stderr,
                         "trial %u row %u q %.7g/%.7g score %.7g/%.7g\n", trial,
                         i, v[0], x.q, v[1], x.score);
            return 1;
          }
          ++count;
          branches += i && r.parent + 1 != int(i);
        }
      }
    std::printf(
        "%u rows with %u backtracks in 128 pointer trees agree with CPU\n",
        count, branches);
    return branches ? 0 : 1;
  }
}
