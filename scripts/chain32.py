"""Build the separate chain-32 experiment from a patched, pinned Splash worktree."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def one(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"unexpected matches ({s.count(old)}) for {old[:100]}")
    return s.replace(old, new)


def geometry(s):
    s = one(
        s,
        "#define SPLASH_TARGET_VERIFY_ROWS 16u",
        "#define SPLASH_TARGET_VERIFY_ROWS 32u",
    )
    # The launch and constant parameter limits depend on lanes * rows.
    return one(
        s,
        "#define SPLASH_MAXIMUM_BATCH_WIDTH 64u",
        "#define SPLASH_MAXIMUM_BATCH_WIDTH 32u",
    )


def indexer(s):
    s = one(
        s,
        "INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree16, SPLASH_TARGET_VERIFY_ROWS)",
        "INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree16, 16)",
    )
    start = s.index("inline void indexer_score_tree_body")
    end = s.index("\n}", start)
    fn = s[start:end]
    fn = one(
        fn,
        "const uint rows = min(TileRows, lane.rows),",
        """const uint offset = TileRows * group.y;
  if (offset >= lane.rows) return;
  const uint begin = lane.first + offset;
  const uint rows = min(TileRows, lane.rows - offset),""",
    )
    fn = one(fn, "(anchor + rows)", "(anchor + lane.rows)")
    # Both query tiles see the same 32 path keys. Product indices stay
    # tile-relative, while ancestry and score destinations are lane-relative.
    fn = one(fn, "if (row < rows &&", "if (row < lane.rows &&")
    fn = fn.replace("lane.first, rows,", "begin, rows,")
    fn = one(fn, "queries + ulong(lane.first)", "queries + ulong(begin)")
    return s[:start] + fn + s[end:]


def gdn(s):
    # Preserve all existing r8 and r16 functions. Under 32 rows the original
    # pending + working buffers would occupy over 52 KiB per threadgroup.
    a = s.index("  Kernel(Name##_r16,")
    b = s.index("\n// Every compiled shape", a)
    macro = s[a:b]
    s = (
        s[:a]
        + macro.replace("SPLASH_TARGET_VERIFY_ROWS", "16u")
        + " \\\n"
        + macro.replace("_r16", "_r32")
        + s[b:]
    )
    s = one(
        s,
        "bfloat rows[Rows * HeadDim];",
        "bfloat rows[Rows == 32 ? 1 : Rows * HeadDim];",
    )
    s = one(
        s,
        "GdnPendingShared<HeadDim, Rows> pending;",
        "GdnPendingShared<HeadDim, Rows == 32 ? 1 : Rows> pending;",
    )
    s = one(
        s,
        "if (token < uint(popcount(pending_path)))",
        "if constexpr (Rows <= 16) if (token < uint(popcount(pending_path)))",
    )
    # Reuse exactly the same summation and FMA order for direct tape reads.
    a = s.index("template <uint Steps> inline float2 gdn_row_pair")
    b = s.index("inline void gdn_fold_rows", a)
    ops = s[a:b].replace("template <uint Steps>", "template <uint Steps, class Source>")
    ops = ops.replace("threadgroup const bfloat *row", "Source row").replace(
        "threadgroup const bfloat *key", "Source key"
    )
    s = s[:a] + ops + s[b:]
    for name in ("gdn_read_chain", "gdn_read_block"):
        start = s.index("inline void " + name)
        end = s.index("\n}", start)
        fn = s[start:end]
        fn = one(
            fn,
            "sgmatrix::Lane at) {",
            "sgmatrix::Lane at, device bfloat *temp, uint stride) {",
        )
        value = (
            "bfloat(output)" if name == "gdn_read_chain" else "bfloat(outputs[n][i])"
        )
        fn = one(
            fn,
            f"shared.rows[token * HeadDim + value_dim] = {value};",
            """{
        auto v = """
            + value
            + """;
        if constexpr (Rows == 32) temp[token * stride + value_dim] = v;
        else shared.rows[token * HeadDim + value_dim] = v;
      }""",
        )
        s = s[:start] + fn + s[end:]
    s = one(
        s,
        "template <uint HeadDim, uint Rows, class State, uint Simdgroups>\ninline void gdn_decode_scan",
        "template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows, class State, uint Simdgroups>\ninline void gdn_decode_scan",
    )
    s = one(
        s,
        "uint value_head, uint lane, uint simd_group) {\n  constexpr uint Steps",
        """uint value_head, uint lane, uint simd_group, GdnTape tape,
                            uint pending_path, device bfloat *temp) {
  constexpr uint Steps""",
    )
    s = one(
        s,
        "    gdn_fold_rows(state, shared.pending, pending, value_dim(batch), at);",
        """    if constexpr (Rows == 32) {
      constexpr uint Kv = (KeyHeads + ValueHeads) * HeadDim;
      const uint key = (value_head / (ValueHeads / KeyHeads)) * HeadDim + gdn_first_column<Steps>(at);
      const uint val = (KeyHeads + value_head) * HeadDim + value_dim(batch);
      for (uint r = 0; r < pending; ++r) {
        uint row = splash_path_row(pending_path, r);
        gdn_advance_row(state, tape.kv + row * Kv + key, float(tape.kv[row * Kv + val]),
                        tape.decay[row * ValueHeads + value_head], float(tape.beta[row * ValueHeads + value_head]));
      }
    } else {
      gdn_fold_rows(state, shared.pending, pending, value_dim(batch), at);
    }""",
    )
    s = s.replace(
        "state, shared, rows, value_dim(batch), at);",
        "state, shared, rows, value_dim(batch), at, temp, ValueHeads * HeadDim);",
    )
    # Each head writes disjoint elements of the existing hidden buffer.
    # The query tile is dead after the scan. Reuse it for the Table16 pack.
    s = one(
        s,
        "threadgroup bfloat *row = shared.rows + token * HeadDim + lane;",
        "threadgroup bfloat *row = (Rows == 32 ? shared.queries : shared.rows) + token * HeadDim + lane;",
    )
    s = one(
        s,
        "    value[g] = float(row[32 * g]);",
        "    value[g] = Rows == 32 ? float(output[32 * g]) : float(row[32 * g]);",
    )
    a = s.index("  gdn_decode_scan<HeadDim, Rows")
    b = s.index("  constexpr uint Passes", a)
    s = (
        s[:a]
        + """  const bool tiled = (params.flags & GDN_TILED_HEADS) != 0;
  device bfloat *temp = lane_hidden + gdn_output_head<KeyHeads, ValueHeads>(group.x, tiled) * HeadDim;
  gdn_decode_scan<KeyHeads, ValueHeads, HeadDim, Rows, State, Simdgroups>(
      state_in, state_out, shared, pending, rows, direct, group.x, lane,
      simd_group, pending_tape, pending_path, temp);
  if constexpr (Rows == 32)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const bfloat *gated_rows = Rows == 32 ? shared.queries : shared.rows;
"""
        + s[b:]
    )
    return one(
        s,
        "shared.rows[local], shared.rows[local + 1]",
        "gated_rows[local], gated_rows[local + 1]",
    )


def gdn_host(s):
    s = one(s, "SPLASH_TARGET_VERIFY_ROWS == 16", "SPLASH_TARGET_VERIFY_ROWS == 32")
    s = one(
        s,
        "path >> SPLASH_TARGET_VERIFY_ROWS",
        "uint64_t{path} >> SPLASH_TARGET_VERIFY_ROWS",
    )
    return one(
        s,
        '(most > SPLASH_GDN_NARROW_ROWS ? "_r16" : "")',
        '(most > 16 ? "_r32" : most > SPLASH_GDN_NARROW_ROWS ? "_r16" : "")',
    )


def fork_source():
    root = Path(__file__).resolve().parents[1]
    params = json.loads((root / "results/swe340-fork116.json").read_text())["votes"]
    indices = (0, 1, 3, 7, 12, 13)
    if len(params) != 7 or any(
        len(w) != 15 or any(x for j, x in enumerate(w) if j not in indices)
        for w in params
    ):
        raise ValueError("unexpected width regression features")
    values = ",\n".join(
        "  {" + ", ".join(repr(w[j]) for j in indices) + "}" for w in params
    )
    return (
        "#include <cstdio>\nnamespace envdraft {\ninline constexpr double forkVotes[7][6] = {\n"
        + values
        + "\n};\n}\n"
        + (root / "native/Fork.inc").read_text()
    )


def runtime(s):
    bridge = (Path(__file__).resolve().parents[1] / "native/Bridge.inc").read_text()
    s = one(
        s,
        '#include "model/EnvDraft.hpp"',
        '#include "model/EnvDraft.hpp"\n' + bridge + "\n" + fork_source(),
    )
    s = one(
        s,
        "    uint32_t lookupLength = 0;",
        "    envdraft::Bridge bridge;\n    envdraft::ForkWidth fork;\n    uint32_t lookupLength = 0;",
    )
    s = one(
        s,
        "    entry.router.choose(index.tokens(),entry.generatedTokens,cap,chain,length);",
        """    entry.router.choose(index.tokens(),entry.generatedTokens,cap,chain,length);
    static const bool forkWidth = std::getenv("ENVDRAFT_FORK_WIDTH") != nullptr;
    static const bool promote = std::getenv("ENVDRAFT_FORK_PROMOTE") != nullptr;
    if ((forkWidth || promote) && entry.router.mode == envdraft::Router::ToolWide && !forcedStep &&
        !entry.router.rows && !verifyBudget && !samplingEnabled(entry) && !entry.router.budget.forceNarrow()) {
      const auto match = index.match();
      const auto hist = index.tokens();
      const bool tool = hist.size() > entry.generatedTokens &&
          hist[hist.size()-1-entry.generatedTokens] == envdraft::toolCall;
      const bool grow = promote && tool && !entry.router.wide && match.length >= 8 &&
          std::ranges::none_of(chain, [&](uint32_t t) { return isStopToken(geometry, t); });
      const bool eligible = (grow || (forkWidth && entry.router.wide)) &&
          !entry.router.selected && chain.size() == 15;
      const auto x = entry.fork.observe(index.tokens(), size_t(match.end) + 1, match.length,
          entry.generatedTokens, entry.router.lastKept, eligible);
      if (eligible && envdraft::ForkWidth::unanimous(x, grow)) {
        entry.router.wide = grow;
        static const bool auditFork = std::getenv("ENVDRAFT_FORK_AUDIT") != nullptr;
        if (auditFork)
          std::fprintf(stderr, "fork-width %llu %llu\\n",
                       static_cast<unsigned long long>(entry.router.serial),
                       static_cast<unsigned long long>(entry.router.cycles));
      }
    }""",
    )
    # A skipped tail may discard the packed view. It still must retire the
    # accepted prefix so the next step can reuse the committed archive.
    s = one(
        s,
        "std::span<const uint64_t> positions) {\n    historyReady = false;",
        "std::span<const uint64_t> positions, uint32_t cap) {\n    historyReady = false;",
    )
    s = one(
        s,
        "saveDraftHistory(graph, entries, logicalPositions);",
        "saveDraftHistory(graph, entries, logicalPositions, step.laneCap);",
    )
    s = one(
        s,
        "positions[0]+16>envdraft::History::limit",
        "positions[0]+(envdraft::archive32() ? cap : 16u)>envdraft::History::limit",
    )
    s = one(s, "|| q.cap>16 ||", "|| q.cap>(envdraft::archive32() ? 32u : 16u) ||")
    s = one(
        s,
        "p.position,{16,10,1}",
        "p.position,{envdraft::archive32() ? q.cap : 16u,10,1}",
    )
    s = one(
        s,
        "      impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);",
        """      if (width == 1 && step.rows == 32 && !constrained && router.directCoefficients() &&
          std::getenv("ENVDRAFT_DIRECT32"))
        envdraft::expert.turbo = true;
      impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);""",
    )
    # A one-token prompt followed by a full verify block spans two KV pages.
    s = one(
        s, "decodeLanePages(0, 1,", "decodeLanePages(0, kv::pagesOf(1 + kDecodeRows),"
    )
    s = one(
        s,
        "checking ? StepCosts::laneBlocks(checkSteps) : 1;",
        "checking ? StepCosts::laneBlocks(checkSteps) : kv::pagesOf(1 + kDecodeRows);",
    )
    s = one(s, "block : {12u, 10u, 11u}", "block : {12u, 10u, 11u, 13u}")
    # Preserve the original router's decision on the *same* 15-token offer.
    # Longer copies can be taken only after selecting a full greedy host chain.
    s = one(
        s,
        "const auto cap = std::min(depth, SPLASH_TREE_CHAIN_TOKENS);",
        "const auto cap = std::min(depth, 15u);",
    )
    s = one(
        s,
        "    if (chain.empty()) return {};\n    const bool samples = samplingEnabled(entry);",
        """    if (chain.empty()) return {};
    const bool samples = samplingEnabled(entry);
    static const unsigned threshold = [] {
      const char *arg = std::getenv("ENVDRAFT_CHAIN32");
      return arg ? unsigned(std::strtoul(arg, nullptr, 10)) : 0u;
    }();
    static const bool confirmed = std::getenv("ENVDRAFT_CONFIRMED") != nullptr;
    static const bool bridge = std::getenv("ENVDRAFT_BRIDGE32") != nullptr;
    if (threshold && (length >= threshold || bridge) && depth == 31 && chain.size() == 15 &&
        (bridge || !confirmed || (entry.router.fullCopies && entry.router.lastKept >= 16)) &&
        entry.router.mode == envdraft::Router::ToolWide && !entry.router.rows &&
        entry.router.canExpand(samples, false) && !forcedStep && !verifyBudget &&
        mostStepRows >= 32 && entry.maxNewTokens - entry.generatedTokens >= 32 &&
        entry.tokens.size() + 32 <= geometry.target.contextTokens()) {
      const auto offer = entry.router.selected ? entry.router.follow : index.proposals(bridge ? 47 : 31);
      const bool aligned = offer.size() >= 31 && std::equal(chain.begin(), chain.end(), offer.begin());
      const bool continued = bridge && length >= 32 && entry.bridge.agrees(entry.generatedTokens,
          entry.router.lastKept, entry.router.fullCopies, *entry.pendingToken, chain);
      const bool baseline = length >= threshold &&
          (!confirmed || (entry.router.fullCopies && entry.router.lastKept >= 16));
      if ((baseline || continued) && aligned &&
          std::ranges::none_of(offer.first(31), [&](uint32_t t) { return isStopToken(geometry, t); }))
        chain = offer.first(31);
      if (bridge && aligned) entry.bridge.save(entry.generatedTokens, uint32_t(chain.size()), offer);
    }""",
    )
    s = one(
        s,
        "    proposals[lane] = impl_->proposeChain(entry, lane, policy, depths[lane]);",
        """    if (!impl_->forcedStep && (width != 1 || constrained || cutoff || !entry.grammarChain.empty()))
      depths[lane] = std::min(depths[lane], 15u);
    proposals[lane] = impl_->proposeChain(entry, lane, policy, depths[lane]);
    if (!impl_->forcedStep && proposals[lane].chain() < 31)
      depths[lane] = std::min(depths[lane], 15u);""",
    )
    s = one(
        s,
        "  const bool wideCopy =",
        """  const uint32_t copyRows = proposals[0].chain() == 31 ? 32u : 16u;
  const bool wideCopy =""",
    )
    s = one(
        s,
        "impl_->mostStepRows >= kDecodeRows && holds[0] >= kDecodeRows && requests[0]->router.canExpand(",
        "impl_->mostStepRows >= copyRows && holds[0] >= copyRows && requests[0]->router.canExpand(",
    )
    s = one(
        s,
        "wideCopy ? StepCosts::forced(width,kDecodeRows,",
        "wideCopy ? StepCosts::forced(width,copyRows,",
    )
    s = one(s, "needsDraft(next, kDecodeRows)", "needsDraft(next, 16u)")
    s = one(
        s,
        "entry.lookup.proposals(rows + kDecodeRows - 1)",
        "entry.lookup.proposals(rows + 15)",
    )
    s = one(
        s,
        "  if (width == 1 && requests[0]->router.audit) {",
        """  if (wideCopy && step.rows == 32 && !std::getenv("ENVDRAFT_AHEAD32")) ahead = false;
  if (width == 1 && requests[0]->router.audit) {""",
    )
    return one(s, "tree[i] = {(2u << i) - 1u,", "tree[i] = {~0u >> (31 - i),")


def history(s):
    s = one(
        s,
        "struct HistoryParams {",
        """inline bool archive32() {
    static const bool on = std::getenv("ENVDRAFT_ARCHIVE32") != nullptr;
    return on;
}

struct HistoryParams {""",
    )
    s = one(s, "retained > 16 ||", "retained > (archive32() ? 32u : 16u) ||")
    s = one(
        s,
        "uint32_t shortSteps = 0;",
        """uint32_t shortSteps = 0;
    int deficit = 0;
    static bool trackDeficit() {
        static const bool on = std::getenv("ENVDRAFT_HISTORY_DEFICIT") != nullptr;
        return on;
    }""",
    )
    s = one(
        s,
        "bool adaptive = refreshOnDrop())",
        "bool adaptive = refreshOnDrop(), bool track = trackDeficit())",
    )
    s = one(
        s,
        "elapsed < every &&",
        "elapsed < every && !(track && elapsed >= 48 && deficit >= 6) &&",
    )
    s = one(
        s,
        "scheduled = false;\n        shortSteps = 0;",
        "scheduled = false;\n        deficit = shortSteps = 0;",
    )
    s = one(
        s,
        "} else shortSteps = 0;",
        """    deficit = replacing ? 0 : std::clamp(deficit + 5 - int(retained), 0, 12);
        } else deficit = shortSteps = 0;""",
    )
    return one(
        s, "if (!reusable) shortSteps = 0;", "if (!reusable) deficit = shortSteps = 0;"
    )


def wide_gate(s):
    s = one(s, "#include <array>", "#include <array>\n#include <cstdio>")
    anchor = 'static const auto overlap = std::getenv("ENVDRAFT_OVERLAP");'
    s = one(
        s,
        anchor,
        """static const bool fixedColumns = std::getenv("ENVDRAFT_FIXED_COLUMNS") != nullptr;
      if (fixedColumns && flags < 2 && group.lanes == 1 && !indexed && !compact && !group.streamed &&
          !group.shared_apart && group.chained && intermediate == 512) flags |= 0xed04u;
      """
        + anchor,
    )
    # Change only the gate/up pair on grouped M8 tiles. Keep the original
    # indexed, column, tiny-expert and downstream kernels in their own paths.
    s = one(
        s,
        "    if (envdraft::expert.turbo && (group.rows == 8 || group.rows == 16) && plan.tileRows() == 8 && hidden == 2048 &&",
        """    static const auto wg = std::getenv("ENVDRAFT_WIDE_GATE");
    const bool wideGate = wg && wg[0]=='1' && !wg[1] && !indexed && !compact &&
        !plan.readsInPlace() && !group.streamed && !group.shared_apart && group.lanes == 1 &&
        group.chained && (group.rows == 16 || group.rows == 32) && intermediate == 512 &&
        activation.empty() && slices.empty() && shape.expertsPerToken == 8 && shape.experts == 256;
    if ((wideGate || (envdraft::expert.turbo && (group.rows == 8 || group.rows == 16))) && plan.tileRows() == 8 && hidden == 2048 &&""",
    )
    return one(
        s,
        "uint32_t flags = group.rows == 8 && gate",
        """if (wideGate) {
        static const bool auditGate = std::getenv("ENVDRAFT_GATE_AUDIT") != nullptr;
        if (auditGate) std::fprintf(stderr, "wide-gate %u rows flags=0x40001\\n", unsigned(group.rows));
      }
      uint32_t flags = wideGate ? 0x40001u : group.rows == 8 && gate""",
    )


def column_counts(s):
    anchor = "  if (is_function_constant_defined(kMoeDownColumnTiles) &&\n      (kMoeDownColumnTiles & ~1u) == 0xed00u"
    return one(
        s,
        anchor,
        """  if (is_function_constant_defined(kMoeDownColumnTiles) &&
      (kMoeDownColumnTiles & ~1u) == 0xed04u && s.format == FmtAF4G64::Id && (K == 2048 || K == 512)) {
    if (rows == 1) {
      float single[1];
      column_dot_rows<FmtAF4G64, 1>(row_at, 1, K, s.w0, s.w1, s.meta, column, 0, K / 32, table, single);
      sums[0] = single[0];
      sums[1] = 0;
      return;
    }
    if (rows == 2)
      return column_dot_rows<FmtAF4G64, 2>(row_at, 2, K, s.w0, s.w1, s.meta, column, 0, K / 32, table, sums);
  }
"""
        + anchor,
    )


def gate_inputs(s):
    # A tile at the end of an expert can have fewer than eight rows. Match
    # the production input convention without reading a different tile.
    s = one(
        s,
        "uint simd_lane) {\n  if constexpr (R == 8 && is_same_v<F, FmtAF4G64>)",
        "uint simd_lane, uint live) {\n  if constexpr (R == 8 && is_same_v<F, FmtAF4G64>)",
    )
    s = one(
        s,
        "return envdraft_gate8(x, s, scale, origin, my, simd_lane);",
        "return envdraft_gate8(x, s, scale, origin, my, simd_lane, (kMoeDownColumnTiles & 0x40000u) ? live : 8u);",
    )
    return one(
        s,
        "w.scale, K, origin, my, w.table, simd_lane);",
        "w.scale, K, origin, my, w.table, simd_lane, p.input_rows ? p.input_rows : tile.rows);",
    )


def linear_host(s):
    s = one(
        s,
        "    if (stageInput) return regInput ? 13u : 12u;",
        """    static const bool burst = std::getenv("ENVDRAFT_SPLIT_BURST") != nullptr;
    if (burst && stageInput && regInput && lanes == 1 && !b.lowTable && config.splits == 16)
      return 16u;
    if (stageInput) return regInput ? 13u : 12u;""",
    )
    s = one(
        s,
        "    if (eight && envdraft::expert.turbo",
        """    static const bool prefetch = enabled("ENVDRAFT_PREFETCH_META");
    static const bool prefetch16 = enabled("ENVDRAFT_PREFETCH_META16");
    if (envdraft::expert.turbo && ((prefetch && lanes == 1) || (prefetch16 && lanes == 2)) &&
        std::any_of(tensors.begin(), tensors.end(), [](const QuantizedSegment &s) {
          return s.formatId == quant_affine_format_of(4, 64);
        })) return 14u;
    if (eight && envdraft::expert.turbo""",
    )
    # Layout 3 assigns half of the rows to each of two y groups. The final
    # group to arrive still reduces all rows in the original split order.
    s = one(
        s,
        "!envdraft::expert.turbo || (lanes != 1 && lanes != 2)",
        "!envdraft::expert.turbo || (lanes != 1 && lanes != 2 && lanes != 4)",
    )
    return one(
        s,
        '    static const auto mode = enabled("ENVDRAFT_TEAM16")',
        """    static const bool pair32 = enabled("ENVDRAFT_PAIR32");
    if (pair32 && envdraft::expert.turbo && lanes == 4 && w.rows == 32 && !b.lowTable &&
        std::all_of(tensors.begin(), tensors.end(), [](const QuantizedSegment &s) {
          return s.formatId == quant_affine_format_of(4, 64);
        })) return 3u;
    static const auto mode = enabled("ENVDRAFT_TEAM16")""",
    )


def mix_host(s):
    s = one(
        s,
        '        step.graph.add("envdraft_up_mix",',
        """        static const bool narrow = std::getenv("ENVDRAFT_MIX16") != nullptr;
        const bool plain16 = narrow && !table;
        step.graph.add("envdraft_up_mix",""",
    )
    return one(
        s,
        "{64, 1, 1}, {128, 1, 1});\n        step.graph.specialize({{5, 1u}});",
        "{plain16 ? 128u : 64u, 1, 1}, {128, 1, 1});\n        step.graph.specialize({{5, plain16 ? 15u : 1u}});",
    )


def mix_kernel(s):
    # Only plain output can use half as many columns. Building Table16
    # also needs a 32-column sum, kept entirely in one SIMD group.
    s = one(
        s,
        "constant bool kEnvRead = kEnvPrefetch",
        """constant bool kEnvMix16 = is_function_constant_defined(kEnvDirect) && kEnvDirect == 15u;
constant bool kEnvRead = kEnvMix16 || kEnvPrefetch""",
    )
    s = one(
        s,
        "  for (uint h = 0; h < 2; ++h)\n    gguf_sg::decode",
        "  for (uint h = 0; h < 2; ++h) {\n    if (gguf_sg::kEnvMix16 && h) continue;\n    gguf_sg::decode",
    )
    s = one(
        s,
        "uint2(2 * tile + h, 0)",
        "uint2(gguf_sg::kEnvMix16 ? tile : 2 * tile + h, 0)",
    )
    s = one(s, "        scores + 16 * h);", "        scores + 16 * h);\n  }")
    s = one(
        s,
        "  const uint col = tile * 32 + lane;",
        """  const uint x = gguf_sg::kEnvMix16 ? lane % 16 : lane;
  const uint col = tile * (gguf_sg::kEnvMix16 ? 16 : 32) + x;""",
    )
    s = one(
        s,
        "  for (uint row = sg; row < 8; row += 4) {",
        """  for (uint row = sg; row < 8; row += 4) {
    if (gguf_sg::kEnvMix16 && row / 4 != lane / 16) continue;""",
    )
    return one(
        s,
        "scores[(stream * 8 + row) * 32 + lane]",
        "scores[(stream * 8 + row) * 32 + x]",
    )


def linear_kernel(s):
    s = one(
        s,
        "constant bool kEnvReg = is_function_constant_defined(kEnvDirect) && kEnvDirect == 13u;",
        """constant bool kEnvBurst = is_function_constant_defined(kEnvDirect) && kEnvDirect == 16u;
constant bool kEnvReg = kEnvBurst || (is_function_constant_defined(kEnvDirect) && kEnvDirect == 13u);""",
    )
    s = one(
        s,
        "  // A winning split has 128 threads, each with four adjacent columns.",
        """  // Read eight partials per pass. Preserve device visibility and the
  // exact left-to-right accumulation used by split_add<64,8,128>.
  if constexpr (L == 1 && is_same_v<F, FmtAF4G64>) {
    if (kEnvBurst && splits == 16 && !(is_function_constant_defined(kEnvLow) && kEnvLow == 1u)) {
      const uint row = tid / 16, start = (tid % 16) * 4;
      float4 sum = {};
#pragma unroll
      for (uint first = 0; first < 16; first += 8) {
        float4 values[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i)
          values[i] = *reinterpret_cast<device coherent(device) const float4 *>(partial(first + i, row, start));
#pragma unroll
        for (uint i = 0; i < 8; ++i) sum = sum + values[i];
      }
#pragma unroll
      for (uint i = 0; i < 4; ++i) store(row, start + i, sum[i]);
      split_release(counter, tid);
      return;
    }
  }
  // A winning split has 128 threads, each with four adjacent columns.""",
    )
    s = one(
        s,
        "constant bool kEnvRead = kEnvStage",
        """constant bool kEnvPrefetch = is_function_constant_defined(kEnvDirect) && kEnvDirect == 14u;
constant bool kEnvRead = kEnvPrefetch || kEnvStage""",
    )
    s = one(
        s,
        "  load(cur);\n  for (uint u = u0;",
        """  load(cur);
  // Each of our two output fragments shares a scale/bias word across
  // both 32-input products. Prime at this split's first 64-input span.
  uint2 pendingMeta = {};
  const auto fetchMeta = [&](uint unit, uint j) {
    uint2 result = {};
    if constexpr (is_same_v<F, FmtAF4G64>) {
      static_assert(S::CPG == 2 && S::CG == 1 && S::UnitSpans == 4);
      result.x = coefficient_source<F>(w0,w1,meta,plane_tile,groups,plane_row+fm,unit,j).meta;
      result.y = coefficient_source<F>(w0,w1,meta,plane_tile,groups,plane_row+fm+8,unit,j).meta;
    }
    return result;
  };
  if (kEnvPrefetch && u0 < u1) pendingMeta = fetchMeta(u0, 0);
  for (uint u = u0;""",
    )
    s = one(
        s,
        "      if (more) load(nxt);",
        """      if (more) load(nxt);
      float2 sharedCoef[2] = {};
      if constexpr (affine64) {
        if (kEnvPrefetch) {
          const uint2 current = pendingMeta;
          if (more) {
            const uint j = us + 1;
            pendingMeta = fetchMeta(u + (j == S::UnitSpans ? 1u : 0u), j % S::UnitSpans);
          }
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf) {
            CoefSource<F> src;
            src.meta = current[nf];
            sharedCoef[nf] = coefficient<F>(src, u, us);
          }
        }
      }""",
    )
    s = one(
        s,
        "\n            if (kEnvShuffle && affine64) {",
        """
            if (kEnvPrefetch && affine64) {
              if constexpr (affine64) cs[h][nf] = sharedCoef[nf];
            } else if (kEnvShuffle && affine64) {""",
    )
    s = one(
        s,
        "is_same_v<F, FmtAF4G64> && (L == 1 || L == 2);",
        "is_same_v<F, FmtAF4G64> && (L == 1 || L == 2 || L == 4);",
    )
    s = one(
        s,
        "const bool paired = L == 2 && (kEnvPair || kEnvTeam);",
        "const bool paired = (L == 2 && (kEnvPair || kEnvTeam)) || (L == 4 && kEnvPair);",
    )
    s = one(s, "sg >> 2 : (tg.y & 1u);", "sg >> 2 : (tg.y & 1u) * (L / 2);")
    s = one(s, "if (paired && r) continue;", "if (paired && r >= L / 2) continue;")
    return mix_kernel(
        one(s, "if (!paired || !r) take(", "if (!paired || r < L / 2) take(")
    )


def lean_host(s):
    # Keep the original shape whitelist for compact AF4G64. Here only the
    # gate/up takes its register path. Down remains a cooperative staged MMA.
    s = wide_gate(s)
    begin = s.index("    const bool compact = small &&")
    end = s.index("    graph.add(indexed ?", begin)
    eligible = one(
        s[begin:end],
        "const bool compact = small && small[0] == '1' && !small[1] &&",
        'const bool lean = std::getenv("ENVDRAFT_LEAN_STAGE") && !indexed && !compact &&',
    )
    eligible = one(
        eligible,
        "(group.rows == 8 || group.rows == 16)",
        "group.rows == 8 && group.lanes == 1",
    )
    return one(
        s,
        "    graph.add(indexed ?",
        eligible + '    graph.add(lean ? "moe_expert_gguf_m8_lean" : indexed ?',
    )


def lean_expert(s):
    s = column_counts(s)
    s = one(
        s,
        "bool Compact = false, class Store,",
        "bool Compact = false, bool Lean = false, class Store,",
    )
    return one(
        s,
        "  threadgroup half *my = stage + simd_group * (Compact ? 256u : kStagedSimdgroupStage);",
        """  static_assert(!Lean || (Rows == 8 && Chained && Projection == 2 && kCoherentInput<Input> &&
                           GGUF_STAGED_STEP == 32 && GGUF_STAGED_COLUMNS == 32 && !Compact));
  // 32x32 weights, followed by the live 8x32 input. The partial store
  // reuses the first 256 halfwords after its original barrier.
  threadgroup half *my = stage + simd_group * (Lean ? 1280u : Compact ? 256u : kStagedSimdgroupStage);""",
    )


def lean_kernel(s):
    s = gate_inputs(s)
    s = one(
        s,
        "bool Matrix, bool Compact = false, bool Indexed = false>",
        "bool Matrix, bool Compact = false, bool Indexed = false, bool Lean = false>",
    )
    s = one(
        s,
        "alignas(16) threadgroup half stage[Compact ? 512",
        """static_assert(!Lean || (Rows == 8 && Tables == 1 && Shared == 1 && !Matrix && !Compact && !Indexed));
  alignas(16) threadgroup half stage[Lean ? 2560 : Compact ? 512""",
    )
    s = one(
        s,
        "moe_gguf_expert_tile<Rows, Shared, 2, true, Compact>",
        "moe_gguf_expert_tile<Rows, Shared, 2, true, Compact, Lean>",
    )
    s = one(
        s,
        "moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation, Compact, Indexed>",
        "moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation, Compact || Lean, Indexed>",
    )
    anchor = 'template [[host_name("moe_expert_gguf_m8_compact")]]'
    return one(
        s,
        anchor,
        """template [[host_name("moe_expert_gguf_m8_lean")]] kernel MoeExpertGgufChainedKernel
    moe_expert_gguf_chained<8, 1, 1, MoeSiluGate, false, false, false, true>;
"""
        + anchor,
    )


def staged_view(s):
    # Only the SIMD group variant supports coherent input. The later
    # threadgroup variant uses both buffers for ordinary device inputs.
    split = s.index("inline void gguf_staged_group_steps(")
    return (
        one(
            s[:split],
            "bt1(stage + KS * Cols,",
            "bt1(kCoherentInput<Input> ? stage : stage + KS * Cols,",
        )
        + s[split:]
    )


def patches():
    return {
        "ops/MoE.cpp": lean_host,
        "metal/kernels/common/moe_gguf_expert_tile.h": lean_expert,
        "metal/kernels/shared/moe_gguf.metal": lean_kernel,
        # The coherent specialization uses b0 exclusively. Even constructing
        # the unused full b1 at +1024 would describe an out-of-bounds view.
        "metal/kernels/common/gguf_staged_tile.h": staged_view,
        "model/History.hpp": history,
        "ops/LinearGguf.cpp": linear_host,
        "metal/kernels/decode/linear_gguf_sgmatrix.metal": linear_kernel,
        "model/Runtime.cpp": runtime,
        "model/Qwen4ExpTarget.cpp": mix_host,
        "ops/LaneRows.hpp": lambda s: one(
            s,
            "kNarrowLaneRows : SPLASH_TARGET_VERIFY_ROWS;",
            "kNarrowLaneRows : rows <= 16ull * lanes ? 16u : SPLASH_TARGET_VERIFY_ROWS;",
        ),
        "metal/kernels/common/kv_paging.h": lambda s: one(
            s,
            "HeadDim / Format::ScaleBlock *",
            "HeadDim / (Format::ScaleBlock ? Format::ScaleBlock : 1) *",
        ),
        "metal/kernels/common/relative_attention_part.h": lambda s: one(
            s, "SPLASH_TARGET_VERIFY_ROWS - 1 <=", "SPLASH_RELATIVE_VERIFY_ROWS - 1 <="
        ),
        "ops/RelativeAttention.cpp": lambda s: one(
            s,
            "chunk.chunk_tokens > SPLASH_TARGET_VERIFY_ROWS",
            "chunk.chunk_tokens > SPLASH_RELATIVE_VERIFY_ROWS",
        ),
        "metal/abi/ExecutionGeometry.h": lambda s: (
            geometry(s) + "\n#define SPLASH_RELATIVE_VERIFY_ROWS 16u\n"
        ),
        "metal/kernels/common/gdn_decode.h": gdn,
        "ops/GDN.cpp": gdn_host,
        "model/QwenState.cpp": lambda s: one(
            s,
            "path >> ExecutionLimits::targetVerifyRows",
            "uint64_t{path} >> ExecutionLimits::targetVerifyRows",
        ),
        "ops/BlockIndexer.cpp": lambda s: one(
            s,
            "scoreGroups(params.lanes, historyTiles) + 1, 1, params.lanes",
            "scoreGroups(params.lanes, historyTiles) + 1, (rows.laneCap + 15) / 16, params.lanes",
        ),
        "metal/kernels/shared/block_indexer.metal": indexer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.base.samefile(args.out):
        parser.error("use an isolated worktree")
    for root in (args.base, args.out):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            != "9b9c018a3c98277a1c245917b24a96858ec18f5a"
        ):
            parser.error("unexpected Splash revision")
    stamp = args.out / "build/chain32.json"
    prior = json.loads(stamp.read_text()) if stamp.exists() else {}
    updates = {}
    for path, fn in patches().items():
        src = (args.base / "runtime" / path).read_text()
        target = args.out / "runtime" / path
        old = target.read_text()
        new = fn(src)
        if old not in (src, new) and hashlib.sha256(
            old.encode()
        ).hexdigest() != prior.get(path):
            raise ValueError(f"refusing to overwrite {path}")
        if old != new:
            updates[target] = new
        prior[path] = hashlib.sha256(new.encode()).hexdigest()
    for target, data in updates.items():
        target.write_text(data)
    stamp.parent.mkdir(exist_ok=True)
    # Only the initial fixtures accept an arbitrary path length. Later tests
    # construct fixed <=16-row trees and assert that geometry at compile time.
    tests = (args.base / "dev/tests/engine/gdn_decode_metal_test.mm").read_text()
    (stamp.parent / "chain32_fixtures.hpp").write_text(
        tests[: tests.index("// Each buffer a decode reaches")] + "}  // namespace\n"
    )
    stamp.write_text(json.dumps(prior, indent=2))


if __name__ == "__main__":
    main()
