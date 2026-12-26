"""Apply the adapter only to a clean, pinned checkout. Build from that directory."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
s = Path(sys.argv[1]).resolve()
commit = "9b9c018a3c98277a1c245917b24a96858ec18f5a"
if (
    subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=s, text=True).strip()
    != commit
):
    sys.exit("Use the Splash revision documented in README")
p = s / "runtime/model/Runtime.cpp"
t = subprocess.check_output(
    ["git", "show", "HEAD:runtime/model/Runtime.cpp"], text=True, cwd=s
)
before = t


def sub(a, b):
    global t
    if t.count(a) != 1:
        raise ValueError(a)
    t = t.replace(a, b)


sub(
    '#include "model/Runtime.hpp"',
    '#include "model/Runtime.hpp"\n#include "model/EnvDraft.hpp"',
)
sub(
    "    if (value.verifyRows == VerifyRows::All) {",
    '    if (value.verifyRows == VerifyRows::All && !std::getenv("ENVDRAFT_WIDE")) {',
)
sub("    LookupIndex lookup;", "    LookupIndex lookup;\n    envdraft::Router router;")
sub(
    "  entry.id = request.id;",
    """  entry.id = request.id;
  entry.router.load(impl_->geometry.target.vocabularySize);""",
)
sub(
    "  impl_->releaseImages(found->second);",
    "  found->second.router.finish();\n  impl_->releaseImages(found->second);",
)
sub(
    """    const std::span<const uint32_t> chain = index.proposals(std::min(depth, SPLASH_TREE_CHAIN_TOKENS));
    if (chain.empty())
      return {};
    const uint32_t length = index.match().length;""",
    """    const auto cap = std::min(depth, SPLASH_TREE_CHAIN_TOKENS);
    auto chain = index.proposals(cap);
    auto length = index.match().length;
    entry.router.choose(index.tokens(),entry.generatedTokens,cap,chain,length);
    if (chain.empty()) return {};""",
)
sub(
    "    const std::span<const uint32_t> copy = entry.lookup.proposals(rows + kDecodeRows - 1);",
    """    if (entry.router.mode == envdraft::Router::Neural || entry.router.selected) return {};
    const std::span<const uint32_t> copy = entry.lookup.proposals(rows + kDecodeRows - 1);""",
)
sub(
    "    proposals[lane] = impl_->proposeChain(entry, lane, policy, depths[lane]);",
    """    if (entry.router.mode == envdraft::Router::AR && !impl_->forcedStep) depths[lane] = 0;
    proposals[lane] = impl_->proposeChain(entry, lane, policy, depths[lane]);""",
)
sub(
    "  const ops::StepRows step = choice.step;",
    """  const bool singleRow = !impl_->forcedStep && width == 1 && requests[0]->router.mode == envdraft::Router::AR;
  const auto tuneRows = !impl_->forcedStep && !impl_->verifyBudget && !constrained && width==1 &&
      requests[0]->router.rows <= impl_->mostStepRows && requests[0]->router.rows <= holds[0] ?
      requests[0]->router.rows : 0u;
  const bool wideCopy = !impl_->forcedStep && !impl_->verifyBudget && !constrained && width==1 &&
      impl_->mostStepRows >= kDecodeRows && holds[0] >= kDecodeRows && requests[0]->router.wide;
  const ops::StepRows step = singleRow ? StepCosts::forced(width,width,std::nullopt) :
      tuneRows ? StepCosts::forced(width,tuneRows,std::nullopt) :
      wideCopy ? StepCosts::forced(width,kDecodeRows,std::nullopt) : choice.step;""",
)
sub(
    "  for (Impl::DecodeLaneResult &lane : lanes)\n    lane.drafted = drafted;",
    """  if (singleRow) drafted = ahead = false;
  if (!impl_->forcedStep && !impl_->verifyBudget && !constrained && width == 1 &&
      !proposals[0].forced && !Impl::samplingPolicy(*requests[0]).samples()) {
    const auto mode = requests[0]->router.mode;
    if (mode == envdraft::Router::Compact || mode == envdraft::Router::Fast) {
      depths[0] = std::min(depths[0],step.rows-1);
      if (wideCopy && proposals[0].chain() >= step.rows-1 &&
          proposals[0].chances[step.rows-2] > 0.0F) {
        drafted = false;
        ahead = requests[0]->lookup.proposals(2*step.rows-1).size() < 2*step.rows-1;
      }
    }
  }
  if (width == 1 && requests[0]->router.audit) {
    requests[0]->router.draftSteps += drafted;
    requests[0]->router.aheadSteps += ahead;
  }
  for (Impl::DecodeLaneResult &lane : lanes)
    lane.drafted = drafted;""",
)
sub(
    "      entry.generatedTokens += laneResult.retained;",
    """      entry.router.observe(entry.lookupChain, {targetTokens, laneResult.retained-1},laneResult.rows.rows);
      entry.generatedTokens += laneResult.retained;""",
)
sub(
    "      if (laneResult.captureLengths.targetTokens <= nextLength) {",
    """      entry.router.buffers(timing.bufferSeconds);
      entry.router.record(result.outputTokens, timing.gpuSeconds, timing.wallSeconds);
      if (laneResult.captureLengths.targetTokens <= nextLength) {""",
)
sub(
    "    impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);",
    """    {
      const envdraft::Scope scope(width==1 ? entries[0]->router.selection() : envdraft::Kernel::Stock);
      impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);
    }""",
)
sub(
    "      tree.calibration = {acceptance.slope, acceptance.intercepts};",
    """      tree.calibration = {acceptance.slope, acceptance.intercepts};
      if (!verifyBudget && !policy.samples() && entry.router.fitted) {
        tree.calibration.slope = entry.router.calibration[0];
        std::copy_n(entry.router.calibration.begin()+1,7,tree.calibration.intercepts.begin());
      }""",
)
sub(
    "      entry.router.buffers(timing.bufferSeconds);",
    """      if (entry.router.labels && laneResult.drafted) {
        const auto tree = draftTree(lane);
        entry.router.train(VerifyBudget::treeLabels(tree.tokens, tree.rows, tree.scores, tree.caps,
            {targetTokens, std::min(laneResult.retained,laneResult.ownSelections)}));
      }
      entry.router.buffers(timing.bufferSeconds);""",
)
# Permit upgrading the exact runtime adapter from commit 106a601.
v1 = "c6d82c6f8af7757e9d9417782e3cd2967e615f52af00e2083efd9aa917ccf411"
if p.read_text() not in (before, t) and hashlib.sha256(
    p.read_bytes()
).hexdigest() not in (
    v1,
    "3628357d64874be7e32cf926ff1ee440156ca21c51511f286d83984ef5cc5950",
):
    sys.exit("Refusing to overwrite local Runtime.cpp changes")
p.write_text(t)
for name in ("Kernel.hpp", "EnvDraft.hpp", "Policy.inc", "Width.hpp", "Width.inc"):
    shutil.copyfile(root / "native" / name, p.parent / name)


def file_patch(rel, changes):
    path = s / rel
    original = subprocess.check_output(["git", "show", "HEAD:" + rel], text=True, cwd=s)
    modified = original
    for a, b in changes:
        if modified.count(a) != 1:
            raise ValueError(a)
        modified = modified.replace(a, b)
    if path.read_text() not in (original, modified):
        sys.exit("Refusing to overwrite " + rel)
    if path.read_text() != modified:
        path.write_text(modified)


file_patch(
    "runtime/ops/LinearGguf.cpp",
    [
        ('#include "Linear.hpp"', '#include "Linear.hpp"\n#include "model/Kernel.hpp"'),
        (
            '    graph.add("gguf_decode_sg_fused" + suffix, std::move(bindings), params,',
            """    graph.add("gguf_decode_sg_fused" + suffix, std::move(bindings), params,""",
        ),
        (
            """    specializeFormats(graph, order);
    return;
  }
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    graph.add(std::string("gguf_decode_sg_")""",
            """    specializeFormats(graph, order);
    if (lanes == 1 && envdraft::kernel != envdraft::Kernel::Stock)
      graph.specialize({{5,static_cast<uint32_t>(envdraft::kernel)}});
    return;
  }
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    graph.add(std::string("gguf_decode_sg_")""",
        ),
        (
            """              {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());""",
            """              {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());
    if (lanes == 1 && s.formatId == GGUF_FMT_AF4G64 && envdraft::kernel != envdraft::Kernel::Stock)
      graph.specialize({{5,static_cast<uint32_t>(envdraft::kernel)}});""",
        ),
    ],
)
file_patch(
    "runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal",
    [
        (
            "namespace gguf_sg {",
            """namespace gguf_sg {
constant uint kEnvRegister [[function_constant(5)]];
constant uint kEnv = is_function_constant_defined(kEnvRegister) ? kEnvRegister : 0;""",
        ),
        (
            """    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) cu[e] = coefficient<F>(src[i], u, e / NC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);""",
            """    const bool registers = F::Id == GGUF_FMT_AF4G64 && L == 1 && kEnv > 0;
    C local[I];
    if (!registers) simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J) {
        if (registers) local[i] = coefficient<F>(src[i], u, e / NC);
        else cu[e] = coefficient<F>(src[i], u, e / NC);
      }
    }
    if (!registers) simdgroup_barrier(mem_flags::mem_threadgroup);""",
        ),
        (
            """          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];""",
            """          for (uint h = 0; h < S::CG; ++h) {
            const uint e = ((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm;
            if constexpr (F::Id == GGUF_FMT_AF4G64 && L == 1) {
              static_assert(I == 2 && S::J == 4 && NC == 16);
              if (kEnv == 1) {
                cs[h][nf] = simd_shuffle(local[us / 2], ushort(e % 32));
                continue;
              }
              if (kEnv == 2) {
                const auto a = coefficient_source<F>(w0,w1,meta,plane_tile,groups,plane_row+nf*8+fm,u,us);
                cs[h][nf] = coefficient<F>(a,u,us);
                continue;
              }
              if (kEnv == 3) {
                CoefSource<F> a;
                a.meta = simd_shuffle(src[us / 2].meta, ushort(e % 32));
                cs[h][nf] = coefficient<F>(a,u,us);
                continue;
              }
            }
            cs[h][nf] = cu[e];
          }""",
        ),
    ],
)
