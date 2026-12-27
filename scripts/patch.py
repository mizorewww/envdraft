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
    '#include "model/Runtime.hpp"\n#include "model/EnvDraft.hpp"\n#include "model/Teacher.hpp"\n#include "model/Graft.hpp"\n#include "model/History.hpp"',
)
sub(
    "    if (value.verifyRows == VerifyRows::All) {",
    '    if (value.verifyRows == VerifyRows::All && !std::getenv("ENVDRAFT_WIDE")) {',
)
sub(
    "  MetalBuffer penaltyTable;",
    "  MetalBuffer penaltyTable, ancestryModel, graftModel;",
)
sub(
    "    LookupIndex lookup;",
    "    LookupIndex lookup;\n    envdraft::Router router;\n    MetalBuffer trainingRows, trainingKV, graftWindow;\n    size_t graftEnd = 0;\n    bool historySeen = false;\n    uint32_t historyPacked = 0, historyAppended = 0;\n    QwenTargetDecodeBuffers::BlockTrace blockTrace;\n    uint32_t trainingPosition = 0, trainingStart = 0;",
)
sub(
    "  std::vector<ops::LaneTable> draftRings(",
    (root / "native/History.inc").read_text() + "\n  std::vector<ops::LaneTable> draftRings(",
)
sub(
    "    std::array<uint32_t, kLaneCount> cacheLengths{};",
    "    saveDraftHistory(graph, entries, logicalPositions);\n    std::array<uint32_t, kLaneCount> cacheLengths{};",
)
sub(
    "    draftModel.addLayers(graph, draftDecodeBuffers(entries), lanes, lengths);",
    """    auto historyBuffers = draftDecodeBuffers(entries);
    packDraftHistory(graph, entries, positions, historyBuffers);
    draftModel.addLayers(graph, historyBuffers, lanes, lengths);""",
)
sub(
    "    decode.step = step;",
    """    decode.step = step;
    if (lanes == 1 && ((entries[0]->router.capture && std::getenv("ENVDRAFT_QSA")) ||
                       ((envdraft::graftPath() || historyReady) && entries[0]->router.mode == envdraft::Router::ToolWide))) {
      entries[0]->blockTrace = {};
      decode.blockTrace = &entries[0]->blockTrace;
    }""",
)
sub(
    "  entry.id = request.id;",
    """  entry.id = request.id;
  entry.graftEnd = 0;
  entry.historySeen = false;
  entry.historyPacked = entry.historyAppended = 0;
  entry.router.load(impl_->geometry.target.vocabularySize);""",
)
sub(
    "  void dropDraftAhead() {",
    "  void dropDraftAhead() {\n    history.invalidate();",
)
sub(
    "  if (layers == Impl::DraftLayers::Run)\n    impl_->backend.settleTail();",
    """  if (layers == Impl::DraftLayers::Run) {
    impl_->history.invalidate();
    impl_->backend.settleTail();
  }""",
)
sub(
    "void Runtime::suspend(uint64_t requestId) {",
    "void Runtime::suspend(uint64_t requestId) {\n  impl_->history.invalidate();",
)
sub(
    "      commitSelected(entry, {targetTokens, laneResult.retained});",
    """      commitSelected(entry, {targetTokens, laneResult.retained});
      if (history.pending && items.size() == 1)
        history.commit(entry.id, entry.tokens.size(), laneResult.retained);
      entry.graftEnd = 0;
      if (entry.router.graftPending) {
        const auto *window = static_cast<const envdraft::GraftWindow *>(entry.graftWindow.contents());
        ++entry.router.graftSteps;
        entry.router.graftChanges += window->applied != 0;
        entry.router.graftTokens += window->applied;
        entry.router.graftPending = false;
      }
      if (envdraft::graftPath() && items.size() == 1 && entry.router.mode == envdraft::Router::ToolWide &&
          entry.blockTrace.scores && !entry.router.capture) {
        // Consume the completed QSA view before another request can reuse the arena.
        const auto &q = entry.blockTrace;
        const size_t end = size_t(q.position) + laneResult.retained;
        const size_t row = laneResult.rows.first + std::bit_width(laneResult.retainedRows) - 1;
        if (end == entry.tokens.size() && end / 4 < q.stride &&
            row * q.stride + end / 4 <= q.scores.sizeBytes() / sizeof(float)) {
          if (!entry.graftWindow)
            entry.graftWindow = backend.allocateBuffer(sizeof(envdraft::GraftWindow), BufferStorage::Shared, "QSA window");
          auto *window = static_cast<envdraft::GraftWindow *>(entry.graftWindow.contents());
          const auto *at = contents<float>(q.scores, "QSA scores") + row*q.stride;
          if (envdraft::selectGraft(*window, entry.tokens, {at, end/4}, 0)) entry.graftEnd = end;
        }
      }""",
)
sub(
    "  impl_->releaseImages(found->second);",
    """  if (envdraft::useHistory() && std::getenv("ENVDRAFT_STATS"))
    std::fprintf(stderr, "envdraft archived %u packed %u appended %u\\n", unsigned(found->second.historySeen),
                 found->second.historyPacked, found->second.historyAppended);
  found->second.router.finish();
  impl_->releaseImages(found->second);""",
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
    if (entry.router.copies.path && chain.size() == 15)
      entry.router.copies.add(entry.router.cycles, entry.generatedTokens, *entry.pendingToken,
          chain, entry.router.selected ? entry.router.follow : index.proposals(31));
    if (chain.empty()) return {};""",
)
sub(
    "    const std::span<const uint32_t> copy = entry.lookup.proposals(rows + kDecodeRows - 1);",
    """    if (entry.router.mode == envdraft::Router::Tail && entry.router.selected && entry.router.follow.size() > rows)
      return copyChances(entry,entry.router.follow.subspan(rows, std::min<size_t>(kDecodeRows-1,entry.router.follow.size()-rows)),entry.lookupLength+rows);
    if (entry.router.mode == envdraft::Router::Neural || entry.router.selected) return {};
    const std::span<const uint32_t> copy = entry.lookup.proposals(rows + kDecodeRows - 1);""",
)
sub(
    "      tree.calibration = {acceptance.slope, acceptance.intercepts};",
    """      tree.calibration = {acceptance.slope, acceptance.intercepts};
      // The first committed token distinguishes free text from Qwen tool XML.
      // Reweight draft branches only. The target sampler is unchanged.
      if (entry.router.toolsEnabled() && lanes == 1 &&
          !verifyBudget && !policy.samples() && !proposals[lane].forced &&
          entry.constraint == ConstraintMode::None && entry.generatedTokens &&
          entry.generatedTokens <= entry.tokens.size() &&
          entry.router.prose(entry.tokens[entry.tokens.size() - entry.generatedTokens] == envdraft::toolCall)) {
        tree.calibration.slope = 0.85F;
        for (auto &z : tree.calibration.intercepts) z -= 0.55F;
      }""",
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
      impl_->mostStepRows >= kDecodeRows && holds[0] >= kDecodeRows && requests[0]->router.canExpand(
        Impl::samplingPolicy(*requests[0]).samples(), proposals[0].forced);
  ops::StepRows step = singleRow ? StepCosts::forced(width,width,std::nullopt) :
      tuneRows ? StepCosts::forced(width,tuneRows,std::nullopt) :
      wideCopy ? StepCosts::forced(width,kDecodeRows,std::nullopt) : choice.step;""",
)
sub(
    "  for (Impl::DecodeLaneResult &lane : lanes)\n    lane.drafted = drafted;",
    """  if (singleRow) drafted = ahead = false;
  // A high-confidence host chain can fill the entire step. The target
  // still checks every candidate and selects the new anchor as usual.
  if (wideCopy && requests[0]->router.hostChain() &&
      proposals[0].chain() >= step.rows - 1 && proposals[0].chances[step.rows-2] > 0.0F) {
    drafted = false;
    const auto reach = 2 * step.rows - 1;
    // Keep the neural tail near the end of a short match. After a miss,
    // the ordinary Run path rebuilds any draft that did not run ahead.
    const auto &router = requests[0]->router;
    ahead = router.toolsEnabled() && router.selected
        ? router.follow.size() < reach : requests[0]->lookup.proposals(reach).size() < reach;
  }
  if (width == 1 && !impl_->forcedStep && !impl_->verifyBudget && !constrained &&
      !proposals[0].forced && !Impl::samplingPolicy(*requests[0]).samples() &&
      requests[0]->router.expectsEnd(step.rows))
    ahead = false;
  if (width == 1 && requests[0]->router.mode == envdraft::Router::Tail &&
      !impl_->forcedStep && !impl_->verifyBudget && !constrained && !proposals[0].forced &&
      !Impl::samplingPolicy(*requests[0]).samples() && step.rows == 8 &&
      requests[0]->router.selected && requests[0]->router.fullCopies >= 2 &&
      requests[0]->lookupLength >= 20 && proposals[0].chain() >= 7 && proposals[0].chances[6] > 0.0F) {
    if (drafted) ++requests[0]->router.skips;
    drafted = false;
    ahead = requests[0]->router.follow.size() < 8 + kDecodeRows - 1;
  }
  if (width == 1 && requests[0]->router.audit) {
    // Never read scratch from an earlier lookahead in the capture path.
    if (requests[0]->router.capture && std::getenv("ENVDRAFT_ACTIVATIONS")) ahead = false;
    requests[0]->router.draftSteps += drafted;
    requests[0]->router.aheadSteps += ahead;
  }
  for (Impl::DecodeLaneResult &lane : lanes)
    lane.drafted = drafted;""",
)
sub(
    "      entry.generatedTokens += laneResult.retained;",
    """      if (items.size() == 1 && entry.router.samples.path)
        entry.router.samples.add(entry.router.cycles, items[lane].logicalPosition, laneResult.rows.rows,
            laneResult.maximumRetained, laneResult.retained, laneResult.accepted, entry.lookupChain.size(),
            entry.lookupLength, entry.router.selected, laneResult.drafted, entry.router.aheadSteps,
            timing.gpuSeconds, timing.wallSeconds, timing.bufferSeconds);
      entry.router.observe(entry.lookupChain, {targetTokens, laneResult.retained-1},laneResult.rows.rows);
      entry.generatedTokens += laneResult.retained;""",
)
sub(
    "      if (laneResult.captureLengths.targetTokens <= nextLength) {",
    """      if (entry.router.capture && items.size() == 1) {
        const auto &r = entry.router;
        if (std::getenv("ENVDRAFT_QSA")) {
          const auto &saved = entry.blockTrace;
          const uint32_t pos = saved.position, kept = laneResult.retained;
          const uint32_t blocks = saved.scores ? (pos + kept) / 4 : 0;
          const uint32_t last = std::bit_width(laneResult.retainedRows) - 1;
          const uint32_t prompt = entry.promptTokens;
          const auto row = size_t(laneResult.rows.first + last) * saved.stride;
          if (pos != prompt + r.trace.size() || prompt > entry.tokens.size() ||
              (blocks && (blocks >= saved.stride || row + blocks > saved.scores.sizeBytes() / sizeof(float))))
            throw std::runtime_error("invalid QSA score interval");
          std::ofstream qsa(std::string(r.capture) + "/" + std::to_string(r.serial) + ".qsa",
                            std::ios::binary | std::ios::app);
          const uint32_t header[] = {0x45445131, uint32_t(r.trace.size()), prompt, pos,
                                     kept, last, blocks, saved.cap};
          qsa.write(reinterpret_cast<const char *>(header), sizeof(header));
          if (r.trace.empty())
            qsa.write(reinterpret_cast<const char *>(entry.tokens.data()), prompt * sizeof(uint32_t));
          if (blocks)
            qsa.write(reinterpret_cast<const char *>(contents<float>(saved.scores, "QSA") + row), blocks * sizeof(float));
          if (!qsa.flush()) throw std::runtime_error("failed to save QSA scores");
        }
        if (std::getenv("ENVDRAFT_TEACHER")) {
          const auto &buffer = decodeArena->all(DecodeTensor::Logits);
          const auto vocab = geometry.target.vocabularySize;
          const auto first = size_t(laneResult.rows.first) * vocab;
          const auto size = size_t(laneResult.rows.rows) * vocab;
          if (first + size > buffer.sizeBytes() / sizeof(float))
            throw std::runtime_error("short target logits");
          std::ofstream teacher(std::string(r.capture) + "/" + std::to_string(r.serial) + ".top",
                                std::ios::binary | std::ios::app);
          envdraft::writeTeacher(teacher, uint32_t(r.trace.size()), laneResult.currentAnchor,
                                 {targetTokens, laneResult.retained}, laneResult.retainedRows,
                                 {contents<float>(buffer, "teacher") + first, size}, vocab);
          if (!teacher.flush()) throw std::runtime_error("failed to save target scores");
          if (std::getenv("ENVDRAFT_FINAL_STATE")) {
            const auto &finals = decodeArena->all(DecodeTensor::FinalHidden);
            constexpr size_t cols = 2048;
            const size_t base = laneResult.rows.first;
            if (geometry.target.hiddenSize != cols ||
                (base + laneResult.rows.rows) * cols > finals.sizeBytes() / sizeof(uint16_t))
              throw std::runtime_error("invalid target hidden shape");
            std::ofstream dst(std::string(r.capture) + "/" + std::to_string(r.serial) + ".fin",
                              std::ios::binary | std::ios::app);
            const auto *hidden = contents<uint16_t>(finals, "target hidden");
            uint32_t mask = laneResult.retainedRows;
            for (uint32_t k = 0; k < laneResult.retained; ++k) {
              const auto index = uint32_t(std::countr_zero(mask));
              mask &= mask - 1;
              const uint32_t header[] = {0x45444631, uint32_t(r.trace.size()) + k,
                                         targetTokens[k], index};
              dst.write(reinterpret_cast<const char *>(header), sizeof(header));
              dst.write(reinterpret_cast<const char *>(hidden + (base + index) * cols), cols * sizeof(uint16_t));
            }
            if (mask || !dst.flush()) throw std::runtime_error("failed to save final state");
          }
          if (std::getenv("ENVDRAFT_REJECTED")) {
            const auto from = laneResult.rows.first;
            const auto *ids = contents<uint32_t>(decodeArena->all(DecodeTensor::InputTokens), "verify rows") + from;
            const auto *tree = contents<ops::TreeRow>(decodeArena->all(DecodeTensor::TreeRows), "verify tree") + from;
            std::ofstream rejected(std::string(r.capture) + "/" + std::to_string(r.serial) + ".rej",
                                   std::ios::binary | std::ios::app);
            envdraft::writeRejected(rejected, uint32_t(r.trace.size()), {ids, laneResult.rows.rows}, tree,
                                    laneResult.retainedRows, {contents<float>(buffer, "rejected") + first, size}, vocab);
            if (!rejected.flush()) throw std::runtime_error("failed to save rejected scores");
          }
        }
        std::ofstream out(std::string(r.capture) + "/" + std::to_string(r.serial) + ".bin",
                          std::ios::binary | std::ios::app);
        const auto write = [&](const auto *p, size_t n) {
          if (n) out.write(reinterpret_cast<const char *>(p), n * sizeof(*p));
        };
        const auto tree = draftTree(lane);
        const uint32_t positions = laneResult.drafted ? draftModel.blockRows(1) - 1 : 0;
        const uint32_t header[] = {0x454c5431, uint32_t(r.trace.size()), laneResult.retained,
          laneResult.rows.rows, laneResult.maximumRetained, laneResult.forcedChain, positions,
          uint32_t(tree.rows.size()), uint32_t(entry.lookupChain.size()), laneResult.currentAnchor};
        write(header,10);
        write(entry.lookupChain.data(),entry.lookupChain.size());
        write(tree.tokens.data(),tree.tokens.size());
        for (auto row : tree.rows) {
          const uint32_t parent = row.parent;
          write(&parent,1);
        }
        write(tree.scores.data(),tree.scores.size());
        write(tree.caps.data(),tree.caps.size());
        if (positions) {
          constexpr auto k = SPLASH_DRAFT_CANDIDATES;
          const size_t n = positions * k;
          write(contents<uint32_t>(decodeArena->all(DecodeTensor::Candidates), "candidates"),n);
          write(contents<float>(decodeArena->all(DecodeTensor::Unary), "unary"),n);
          const auto *edges = contents<float>(decodeArena->all(DecodeTensor::TopPartialValues), "edges")
                            + n * SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
          // Only predecessor zero is defined at the first position.
          write(edges,k);
          write(edges+k*k,(n-k)*k);
          if (entry.trainingKV) {
            std::ofstream kv(std::string(r.capture)+"/"+std::to_string(r.serial)+".kv",
                             std::ios::binary | std::ios::app);
            const uint32_t prefix[] = {0x45444b31, uint32_t(r.trace.size()), laneResult.currentAnchor,
                                       entry.trainingStart, entry.trainingPosition};
            kv.write(reinterpret_cast<const char *>(prefix),sizeof(prefix));
            const auto *buf = static_cast<const uint16_t *>(entry.trainingKV.contents());
            kv.write(reinterpret_cast<const char *>(buf),8*2048*2);
            uint16_t frame[5][2][256];
            for (uint32_t t=entry.trainingStart;t<entry.trainingPosition;++t) {
              const uint32_t slot = t % 2048;
              for (uint32_t i=0;i<5;++i) {
                const auto *k = buf+(8+i*512)*2048;
                const auto *v = k+256*2048;
                for (uint32_t j=0;j<256;++j) {
                  frame[i][0][j] = k[((j/128)*2048+slot)*128+(j%128)];
                  frame[i][1][j] = v[j*2048+slot];
                }
              }
              kv.write(reinterpret_cast<const char *>(frame),sizeof(frame));
            }
            if (!kv.flush()) throw std::runtime_error("cannot write draft KV");
          }
          if (entry.trainingRows) {
            std::ofstream act(std::string(r.capture)+"/"+std::to_string(r.serial)+".act",
                              std::ios::binary | std::ios::app);
            const uint32_t info[] = {0x45444131, uint32_t(r.trace.size()), laneResult.currentAnchor, 8};
            act.write(reinterpret_cast<const char *>(info), sizeof(info));
            act.write(reinterpret_cast<const char *>(entry.trainingRows.contents()), entry.trainingRows.sizeBytes());
            if (!act.flush()) throw std::runtime_error("cannot write training data");
          }
        }
        if (!out.flush()) throw std::runtime_error("cannot write local lattice");
      }
      entry.router.buffers(timing.bufferSeconds);
      entry.router.record(result.outputTokens, timing.gpuSeconds, timing.wallSeconds);
      if (laneResult.captureLengths.targetTokens <= nextLength) {""",
)
sub(
    "          if (!impl->emitTerminalAnchor(entry, result))\n            result.firstToken = entry.pendingToken;",
    """          if (!impl->emitTerminalAnchor(entry, result))
            result.firstToken = entry.pendingToken;
          else
            entry.router.record(result.outputTokens, 0.0, 0.0);""",
)
sub(
    "    impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);",
    """    {
      const auto &router = requests[0]->router;
      envdraft::Scope profile(width == 1 && step.rows <= 8 && !constrained,
                              router.expertOrder(), router.directCoefficients());
      if (width == 1 && step.rows == 16 && !constrained && router.directCoefficients() &&
          envdraft::useDirect16())
        envdraft::expert.turbo = true;
      impl_->encodeTargetDecodeForward(target, entries, items, step, *reads);
    }""",
)
# Capture the input block and each layer's KV before the current step commits.
# Only write live slots, once per request. Ring memory can also contain stale slots.
sub(
    "        draftModel.addLayers(graph, buffers, lanes, lengths);",
    """        if (lanes == 1 && entries[0]->router.capture && std::getenv("ENVDRAFT_TRAIN_STACK")) {
          auto &lane = *entries[0];
          if (!std::getenv("ENVDRAFT_ACTIVATIONS") || draftModel.blockRows(1) != 8 ||
              geometry.draft.hiddenSize != 2048 || geometry.draft.layers != 5)
            throw std::logic_error("unexpected DFlash training geometry");
          const auto pos = cacheLengths[0];
          if (pos < lane.trainingPosition) throw std::logic_error("draft position regressed");
          lane.trainingStart = std::max(lane.trainingPosition, pos > 2047u ? pos-2047u : 0u);
          lane.trainingPosition = pos;
          constexpr uint32_t cols = 2048, bytes = (8 + 5*512)*cols*2;
          auto &saved = lane.trainingKV;
          if (!saved) saved = backend.allocateBuffer(bytes,BufferStorage::Shared,"training KV");
          ops::RowCopy::add(graph,buffers.hidden[0],{0,cols,0},saved,{0,cols,0},8,cols);
          for (uint32_t i=0;i<5;++i) {
            const auto &ring = states.draft(lane.stateLane)[i];
            if (ring.keys.sizeBytes()!=256*cols*2 || ring.values.sizeBytes()!=256*cols*2)
              throw std::logic_error("wrong training ring size");
            ops::RowCopy::add(graph,ring.keys,{0,cols,0},saved,{8+512*i,cols,0},256,cols);
            ops::RowCopy::add(graph,ring.values,{0,cols,0},saved,{8+512*i+256,cols,0},256,cols);
          }
        }
        draftModel.addLayers(graph, buffers, lanes, lengths);""",
)
# Capture only the last draft MLP in an explicit private, un-timed run.
sub(
    "      draftModel.addHead(graph, buffers, draft);",
    """      if (lanes == 1 && entries[0]->router.capture && std::getenv("ENVDRAFT_ACTIVATIONS")) {
        if (layers != DraftLayers::Run || draftModel.blockRows(1) != 8 ||
            geometry.draft.hiddenSize != 2048 || geometry.draft.layers != 5 ||
            geometry.draft.intermediateSize != 6144)
          throw std::logic_error("unsupported draft activation layout");
        auto &rows = entries[0]->trainingRows;
        constexpr uint32_t stride = 2048+6144+512+2048;
        if (!rows)
          rows = backend.allocateBuffer(8*stride*sizeof(uint16_t), BufferStorage::Shared, "training rows");
        const auto save = [&](MetalBuffer buf, uint32_t cols, uint32_t offset) {
          ops::RowCopy::add(graph, buf, {0,cols,0}, rows, {0,stride,offset}, 8,cols);
        };
        save(buffers.hidden[1], 2048, 0);
        save(buffers.intermediate, 6144, 2048);
        save(buffers.dynamic, 512, 8192);
        save(buffers.residual, 2048, 8704);
      }
      draftModel.addHead(graph, buffers, draft);""",
)
sub(
    "      draftModel.addSelection(graph, selection, draft);",
    """      envdraft::GrowScope grow(lanes == 1 && !verifyBudget && step.rows == 8 &&
          step.laneCap == 8 && floor == 0 && !proposals[0].forced && !proposals[0].chain() &&
          entries[0]->router.growDirect() &&
          entries[0]->constraint == ConstraintMode::None && !samplingPolicy(*entries[0]).samples());
      envdraft::PointerScope pointer(lanes == 1 && !verifyBudget && step.rows == 8 &&
          step.laneCap == 8 && floor == 0 && !proposals[0].forced && !proposals[0].chain() &&
          entries[0]->router.mode == envdraft::Router::ToolWide && !envdraft::grow &&
          entries[0]->constraint == ConstraintMode::None && !samplingPolicy(*entries[0]).samples(),
          entries[0]->tokens, entries[0]->promptTokens);
      static const auto prune = std::getenv("ENVDRAFT_ANCESTORS");
      const bool rerank = prune && *prune && lanes == 1 && !verifyBudget && step.rows == 8 &&
          step.laneCap == 8 && floor == 0 && !proposals[0].forced && !proposals[0].chain() &&
          entries[0]->router.mode == envdraft::Router::ToolWide && !envdraft::grow && !envdraft::window &&
          entries[0]->generatedTokens && entries[0]->constraint == ConstraintMode::None &&
          !samplingPolicy(*entries[0]).samples() && geometry.target.vocabularySize == 248320;
      if (rerank && !ancestryModel) {
        auto buffer = backend.allocateBuffer(envdraft::branchBytes, BufferStorage::Shared, "ancestor scores");
        envdraft::readBranches(prune, buffer.contents());
        ancestryModel = std::move(buffer);
      }
      envdraft::BranchScope scorer(rerank ? &ancestryModel : nullptr);
      draftModel.addSelection(graph, selection, draft);
      if (envdraft::graftPath() && lanes == 1 && step.rows == 8 && step.laneCap == 8 && floor == 0 &&
          !verifyBudget && !forcedStep && !proposals[0].forced && depths[0] >= 7 && draftModel.blockRows(1) == 8 &&
          entries[0]->router.mode == envdraft::Router::ToolWide && !entries[0]->router.capture &&
          entries[0]->graftEnd && entries[0]->graftEnd == entries[0]->tokens.size() &&
          entries[0]->graftEnd == logicalPositions[0] && entries[0]->constraint == ConstraintMode::None &&
          !samplingPolicy(*entries[0]).samples() && !samplingPolicy(*entries[0]).thinkingCutoff &&
          !envdraft::grow && !envdraft::window && !rerank && geometry.target.vocabularySize == 248320) {
        if (!graftModel) {
          auto bytes = backend.allocateBuffer(sizeof(envdraft::GraftModel), BufferStorage::Shared, "graft forest");
          envdraft::readGraft(envdraft::graftPath(), *static_cast<envdraft::GraftModel *>(bytes.contents()));
          graftModel = std::move(bytes);
        }
        const auto &window = entries[0]->graftWindow;
        static_cast<envdraft::GraftWindow *>(window.contents())->chain = proposals[0].chain();
        entries[0]->router.graftPending = true;
        graph.add("envdraft_graft",
                  {selection.candidates, selection.unary, selection.partialValues, selection.treeTokens, selection.trees,
                   selection.treeScores, selection.treeSizes, selection.treeCaps, graftModel, window},
                  {1,1,1}, {64,1,1});
      }
      if (lanes == 1 && entries[0]->router.mode == envdraft::Router::Tree &&
          !verifyBudget && step.rows == 8 && step.laneCap == 8 && floor == 0 &&
          !proposals[0].forced && !samplingPolicy(*entries[0]).samples() &&
          entries[0]->constraint == ConstraintMode::None)
        graph.add("envdraft_prune",
                  {selection.treeTokens, selection.trees, selection.treeScores,
                   selection.treeSizes, selection.treeCaps}, {1, 1, 1}, {16, 1, 1});""",
)
sub(
    "    ops::DraftSelector::addVerifyRows(graph, selection, step, floor);",
    """    if (drafted && lanes == 1 && step.rows == 8 && step.laneCap == 8 &&
        floor == 0 && !verifyBudget && !forcedStep && !proposals[0].forced &&
        !samplingPolicy(*entries[0]).samples() && entries[0]->constraint == ConstraintMode::None)
      floor = entries[0]->router.draftFloor();
    if (live) {
      // The previous tail produces draft layers, not candidate probabilities.
      // Wait for both it and the current tree before touching shared memory.
      backend.settleTail();
      live->timing = backend.submitCommandAsync(graph.command()).wait();
      const auto current = draftTree(0);
      if (envdraft::Router::currentWide(current.scores))
        live->selected = StepCosts::forced(1, kDecodeRows, std::nullopt);
      graph = newGraph(GraphSite::DecodeDraft);
    }
    ops::DraftSelector::addVerifyRows(graph, selection, live ? live->selected : step, floor);""",
)
sub(
    "  void encodeDraftBatchGraph(CommandGraph &graph,",
    """  struct LiveSelection {
    ops::StepRows selected;
    CommandTiming timing{};
  };
  void encodeDraftBatchGraph(CommandGraph &graph,""",
)
sub(
    "float floor, DraftLayers layers, bool drafted) {",
    "float floor, DraftLayers layers, bool drafted, LiveSelection *live = nullptr) {",
)
sub(
    "  impl_->encodeDraftBatchGraph(draft, entries, {logicalPositions.data(), width}, {depths.data(), width},",
    """  Impl::LiveSelection decision{step};
  const bool useLive = envdraft::Router::liveWidth() && width == 1 && drafted &&
      requests[0]->router.mode == envdraft::Router::ToolWide && !proposals[0].chain() &&
      !proposals[0].forced && !constrained && items[0].stateCaptures.empty() &&
      !impl_->forcedStep && !impl_->verifyBudget && !tuneRows && !wideCopy &&
      impl_->mostStepRows >= kDecodeRows && holds[0] >= kDecodeRows &&
      step.rows == 8 && step.laneCap == 8 && !choice.floor &&
      impl_->draftModel.blockRows(1) == kDecodeRows &&
      !Impl::samplingPolicy(*requests[0]).samples() && !Impl::samplingPolicy(*requests[0]).thinkingCutoff;
  const auto beforeSelection = useLive ? AwakeClock::now() : planned;
  impl_->encodeDraftBatchGraph(draft, entries, {logicalPositions.data(), width}, {depths.data(), width},""",
)
sub(
    "                               proposals, step, choice.floor, layers, drafted);",
    """                               proposals, step, choice.floor, layers, drafted, useLive ? &decision : nullptr);
  if (useLive) {
    step = decision.selected;
    maximumRetained[0] = lanes[0].maximumRetained = std::min(
        requests[0]->maxNewTokens - requests[0]->generatedTokens, step.laneCap);
    decision.timing.wallSeconds = std::chrono::duration<double>(AwakeClock::now() - beforeSelection).count();
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
    if (impl_->stepCosts || impl_->costLine) {
      impl_->stepChoices.back().rows = step.rows;
      impl_->stepChoices.back().laneCap = step.laneCap;
    }
#endif
  }""",
)
sub(
    "items = std::move(copiedItems), step,",
    "items = std::move(copiedItems), step, extraWall = decision.timing.wallSeconds, extraGpu = decision.timing.gpuSeconds,",
)
sub(
    "    return impl->finalizeDecode(lanes, items, timing, *reads, step, planned, constrained);",
    """    if (extraWall > 0) {
      timing.wallSeconds += extraWall;
      timing.gpuSeconds += extraGpu;
      if (timing.bufferSeconds.size() >= 2)
        timing.bufferSeconds[timing.bufferSeconds.size() - 2] += extraGpu;
    }
    return impl->finalizeDecode(lanes, items, timing, *reads, step, planned, constrained);""",
)
sub(
    "ahead ? tailPart : nullptr, layers == Impl::DraftLayers::RanAhead,",
    "ahead ? tailPart : nullptr, !useLive && layers == Impl::DraftLayers::RanAhead,",
)
# Refuse unknown local changes while supporting the published adapters.
v1 = "c6d82c6f8af7757e9d9417782e3cd2967e615f52af00e2083efd9aa917ccf411"
if p.read_text() not in (before, t) and hashlib.sha256(
    p.read_bytes()
).hexdigest() not in (
    v1,
    "9926ee84441de0d98cc8934fc37f9d90efc553b5bde46341c01406168069886c",
    "2acff9a773737f9fcf858a490ca272232b3acf9f4f4ddd9352c970f461d65f1b",
    "16b133891835036f9b920264b3f580fd43789befdc0d61754d7600be7688e725",
    "c10df636627e5572ea3859a10e0f321ed410fa4a117b3c26ff1588e9bad41a9c",
    "d0e658398ec9799d1c4163a6928f0e909dcd87e2ef1e988113deff9e79cde207",
    "53a0dcb4a075905eb128f00c894d435688bceacd02aead95e6fabf26ffb7c5f8",
    "7c4de6838025829aec2c3c20df4183e0c8bc9c7988795507ce7a7153a06a853c",
    "8c38bc31dd50ef1b81ba3b5c62e8089e8bac3e282338d959d28a2450284bc90e",
    "d7c70033326ff33b8f601922792137973507bde134004fcf8258a67b8aeeb691",
    "c72276026c25a7ee8bcd1e9fa60830b8fa1a50d735706642c7584008a7a745a8",
    "dde60cb2be0fdfb307cb5e18568321348e202342de7aad4a956cc78b07feeb3d",
    "1a949d04f18152a3e2df7a9490c1efacd83944848476ea75edbfc68ccc5ef68e",
    "666bb78eae6282884b33032f06a881101344482b926d235d9839f498e8c16d6c",
    "a5072810e9c80cb28ce45bed865696dc1ffe39d8a285bdb34e17180d8fbc5836",
    "1d4cc4432500bc48d0e5f4cce0c6d9a62650e3b6c6e38b1ab8c3703f2f1f9af0",
    "03f3bd067fce6a61356a8c039e52cabfba3cf01a9b730db5f2270b4bf3d86385",
    "4f5358954cfa729053f1db132a7930c4224e6e605a39ecaadaffbc306cbd3724",
    "446aef812e8c605b7313072c22abf54f70f634f317825859dbc1a659ed2b5766",
    "c9acc0b2d301bd7eff4241d79a3643852ef34d6aaf81088eb7ff01cfd0b6bee4",
    "53793c2b007ac08cd71ccd02d15832ae1fde511b4e4717961ed68e02bde6f7f9",
    "686be01db2f5d29b3c72eae4f9b08293f2c7f8490501622983bb523520622fdf",
    "18bd4b10b92bb9ff4555f691fd31bb1b060e39a4fa4ee6628a644b725e38b12d",
    "9c5e7dd7b7f506feb67f7964061e44d7dd314c1a52d399942fe40094e97503ce",
    "3628357d64874be7e32cf926ff1ee440156ca21c51511f286d83984ef5cc5950",
    "76a48439b776fe82692a15e07c5701f120dbca3f1b1a467aa62d0124c363e1dd",
    "045a9271d80b7a063a44a7d28ab1ec31f26e9312bf6524a135ec3ce58bcaa8c4",
    "68fade6b2a986982dbbca7c89756ab011211f7b7c4525745567c7b704a142805",
    "902e4804f908025efc3b7df21fdb4bb7f5b21398e989569f2962337af98e25a4",
    "a29ed87b1b9e20e02db4b04d16f42236e6408d52921dbf6daa385c99272bb804",
    "2705ecfbf300c720413ea4dc7295de4fd0f0dbe424c324a435ae64c294d31c93",
    "45279f498f2f6b3fcd6efff49f514a4861e2754b6e8152685883de23a0c17ae3",
    "22b8eb120fce721b0fdbf815cb9eb7b46c5cf035b273442b45c7b6ccd584043c",
):
    sys.exit("Refusing to overwrite local Runtime.cpp changes")
if p.read_text() != t:
    p.write_text(t)
for name in (
    "Align.hpp",
    "AlignPolicy.hpp",
    "Align.inc",
    "Budget.hpp",
    "Budget.inc",
    "Long.inc",
    "Expert.hpp",
    "Independent.hpp",
    "Pack.hpp",
    "EnvDraft.hpp",
    "Fusion.hpp",
    "Fusion.inc",
    "SharedBank.hpp",
    "Teacher.hpp",
    "Graft.hpp",
    "History.hpp",
    "CycleProfile.hpp",
    "Policy.inc",
    "Width.hpp",
    "Width.inc",
):
    src, dest = root / "native" / name, p.parent / name
    if not dest.exists() or src.read_bytes() != dest.read_bytes():
        shutil.copyfile(src, dest)


def file_patch(rel, changes):
    path = s / rel
    original = subprocess.check_output(["git", "show", "HEAD:" + rel], text=True, cwd=s)
    modified = original
    for a, b in changes:
        if modified.count(a) != 1:
            raise ValueError(a)
        modified = modified.replace(a, b)
    # Known, reproducible intermediate versions only. Never overwrite an
    # unrelated local edit in a shared Splash checkout.
    previous = {
        "runtime/ops/GDN.cpp": {
            "5cb879dbe3ac3b331a54403c57c0f25c6597d482836325332d099d78b583e7f2",
            "eebf978ee6c071244c5844279a32be702ef28239ee57044a908155c6ee2eab98",
        },
        "runtime/metal/kernels/shared/moe.metal": {
            "db05e9abee617949a5b9b776e36f0887b2736fb7f29f8bf9b3568014f70c58b6",
            "30ae49c7c5ba276db9f1300ed6220112fc3c7a207d1e4973f4e9d9e576a255b8",
            "8c024de72d9db88282f095129cf314e5c173eaf5f30e3b9bcb53138427411a8f",
        },
        "runtime/metal/MetalBackend.mm": {
            "dcf797662cd190c5c8a99be884d5c941b42f469dc9e7e8eeb2fed784d04cb8a6",
            "35501f31fbfdb61e98e51341a0edfae410034ce55580eaf190e4cb6687b38be0",
            "47ebe0bb66bd24385315b47cfad719676fb423a6271060ef996d237782de75a5",
            "59fc5a15efadc427caf4cf89ce8931345b90c5d322ada55d3fcb3f186d2929ba",
            "f7cd50d9b09d8572604af96a285518112fcc05a4aee2856625ef98097966ab17",
            "b5af7eb0b84b321d745511efc28f00d245cfa9bc6443de372d52c9e688030114",
            "ed554012de4bb06552c4ed26fb984900d3cb2b76dfe32702f8bf890571f76753",
            "6b658795b2c6aad6bc638e72d3fc4344b158a19f4b675f150ec64668a6d18e3c",
            "bc0b8330ef5fa864a64bc7b89833f2bb455f9202374b88b00acd5be824fbd416",
            "11163d9d7ea1c32b95dc5a9959940111005b8c336f345c59406ea8742d2ee414",
            "2f6b5c90340d53e90db3c32221b1568f12671e659b02679ed68a6f648c3a4a92",
        },
        "runtime/ops/DraftSelector.cpp": {
            "ca2bc06b1392d43587eec6d2ac060b4d8ede0216dde19c6f3e43ccee7bb216bc",
            "3926255a2c58b4405c000c74413644f422d3edd51acc467fd66e66ed36cd3412",
        },
        "runtime/metal/kernels/decode/sampling.metal": {
            "c5cc837f961cb923b3243a8596ac341ecfe0a851e96b31ec4ee1bf6a8c08ef29",
            "324b605826863c810f1633bdbe05eb41e4b08588100381aa6d9af5c8d7abbf4e",
            "861357f9a51ec25dd37589913dfe0549391237b60506dcc32f5e42721cf3ac5e",
            "d2fdb1decfabd191aa6617da984515c225b7d0f7f04fa6f71907012b42306b31",
            "0a9b178dca47e8cbf0340f51f88c026d9b664b2656cbc3e580ad70e14bf929e7",
            "07e4996444518d77f34aedb93c241b376cfcb13a4b021e3adbf472f8fd2b05e2",
            "cf971fe289f06dc80efcf4204b628054d240c4de31ebba8f780989a2d4a2e007",
        },
        "runtime/model/Qwen4ExpTarget.cpp": {
            "06950c54f588a1556780d515fca252265e58665c6b8b8bac5a4fb94f76dbd9ef",
            "6c946eb103ccefac3e6759e9b59e93f09ab04c9700233244af8362d052efc777",
            "8b5138d63d2853f20e3d57104531383ca77d17a11bc9feb9062795be19f826c9",
            "22a6f3b38c5ace9a5e6ac62253d6823872f49d5e3daf3ef7c63f756554bc4522",
        },
        "runtime/ops/MoE.cpp": {
            "9b4aa758a38dc2d5b16741dc6b278f1fb457dd57d999b8cabecb3b545ab1bb97",
            "c0c39283946e41d57949e870338409a2ce2370fba5e81512ce7d07e509da9f1a",
            "21e7cec8dc78952fb917f197eb14e44ff78688b9fa9ebbb5cf6b347c9c702c85",
            "fd0059bcbd93a9335577c9f6dea9e5302577cf069c3742d4209b257f5a63b8db",
            "c73bbe119e705dc13d510739ebd8b5aa7a1517cafcfac37789fb39b7ee2ebd24",
            "2d6cb09eeca4d55a1080d9de1374fc776615de213648ae81adea975a3b9d37a1",
            "a253f5a184630dc054cd738e6832422a037352901f957ff88aeb304525c26113",
            "b79faa0f764f608060541afde0a2f55df80634922c87face3dcc79f5fdedfac4",
            "d6f0c45c037ab002b5d1f7b7ae494e835233443f7d526830e2f10891afbf4f41",
            "199dc189bb1ac1a68d11ec36c78ee5c7c3b4dccd0522b2a85bbd618472c12321",
            "d4acad5fdca427ad1768338d2567350f25a7929b116f35c8782a97b4666cf3f0",
            "b7cb17d7201d84e0e3867453fbde31cee7adaa482ff446dd46db4ac26d21faaa",
        },
        "runtime/metal/kernels/shared/moe_gguf.metal": {
            "ca3b7c942357eddedbfb3d6cd9df5eedce62a14abdef3d50a6439511344a47c0",
            "ce3620b5e86e7c1dd56df46a3c22edb89d87c3fe1434068fa39e8b14e153bbd7",
            "eff46ca96fe42fdfd5f6ad56763f2c9f58edc7daf1be1f0abba56eb7e1096193",
            "86285d94098a273386fecf669585fc904b8f9e5fdaa4e3dd8a50297342a1ed5f",
            "7e7ece6376e10e13f90ca9d0f517748586800bf1654791b12485aa2518f6cd28",
            "00a5c156c3ac9c8646c2bbe0c89cda2c18fafcc6473655e558c020ecf7781619",
        },
        "runtime/metal/kernels/common/moe_gguf_expert_tile.h": {
            "e9d375a0e219c52026d57d2ca2d988b9ae5298cd6157ce6b3990dcc67c8c9538",
            "1519d235aa6d0d89457cc581bdc33af816966dce7d035ca2a3a07ade48bcdaa2",
            "6ff14e4a52bdbceba5922e1089be4fcb5a8f291516313953ba3977ddfdbbc333",
        },
        "runtime/ops/KernelSelection.cpp": {
            "5c520df6abf1c3c0d20bcceb66772082e8fd269534e0b1c42e86e14dfc2b29ed",
        },
        "runtime/ops/LinearGguf.cpp": {
            "1421597a792028150de51d8c3732038ca0a11eaa9bbb1f75c96666081d9ed09e",
            "943ca0b90d9228aca34c31dff2aac3f3ad6092ee660cda237ba389b35e6320a7",
            "3875b335b9504fcc4cb93a04981f30fc17b87cdad01c1adfb181df030ef3d261",
            "92ae1648624c82c365f31ea22a165bb77703e98691bb19e68062e88421bf9dba",
            "7117ea1f65a09a013a58c0cc4f928d35713edddcb2d91c81621cfd7535ca1908",
            "5365d527017cf3d873b0cbcd491f646a6719f14ce809937639d100b61a466f58",
            "6ae601837ab25f5f672a7f92e3f81a645a667896477c9048cae68ff5246dc19a",
            "de21b01a5c0e560504e9729b0dd31265c42a3f6aa0de7de1324ad812ff435806",
            "75e5409dae71c2f27071cb4054a293fe6d606fbb0209443981c0b734b4bd2946",
            "6f069dc1e2f7f02f44eea1e8ac42b21b19f1f10b9674857ca1fbd813fee480c2",
            "12dfa53902fb3c2981bed80dd59c20fb2fabcb963d7d4dae5d28b2da16888a8c",
            "50bf686900f217c45afc9c6252082f603c1e980fc47836f93183c56d87cbe6b9",
            "ddfa03a0857ab92e6cdf4e00cd94695965c5c830debe24f68cfafc9edfe3a76f",
            "2c217d898f262a09a391fc790935dd438c1badf480167e81cfcd2b0a04bff64b",
            "50a1971e5f27f7c49fba703fc037acb778371d9b41e9fd957b173ada2e498af5",
            "38d9ec3bec2e57502e5b5183f09d3c8d55395da4533e9d3f455923fe44cef2be",
            "a8f3acdf092729ef8d314df58c687be473039d233a8a9d5dd9ef197c3900682d",
        },
        "runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal": {
            "379609d499959eff61608cd66bbff45117cd7eacd0586274fa7c948d822695d2",
            "22527c320d9c7590bed03e3e53718b22c49eb8b87390561b59fc3e2358b90322",
            "41b994e7b99e419f6ed8f3c68c426db8dc2dff80c449f214e7dfe66cc681c5f2",
            "e9d15be4facdd3e9c4cbce5e1d6f196687d6bdf683c972ef7c292d9cefa718a7",
            "5d0b0056ff0e94b7578da8b4de14609d8bff3760141b0bf60641272b4e92d7cc",
            "08a893365bfc3b0f3fa40085ad0c16e1bf8ba5037aad4a8457803665e2729d14",
            "a969cab4e93753dfe49e1526f181cc351370d7af3fef3e2abab79e872e9a3e69",
            "405f9ec8e2eade17a108fafd402320ad4f228c8b35603b38ac73b4ffa385cc7f",
            "82e4a17c29ccb285370bd52b6133b83082a59c2b679f1c2959e3eab3ea2248ac",
            "c7063c3208601c0a6ceb9dbb3021247be9f5790a3114da14e2084d22740703bc",
            "f7d939923e6463a26c8c0712ee961a66c5d36f2591f40750f56340043cbd2176",
            "4e7cf4699382af70a32ce5c31140487f6b02a14ab0ba912be68211d69fcce041",
            "a986a28bc68490df95502600114f95678cb2d28382f04fdfad86e466de647bd7",
            "61786dc24f19931da66ba3f7dbb1e73a746592f1a658ab718f0bfc7a0f08a5b5",
            "c56b8c1de338f3aafcf7989af55591d7f6a4d18f69e59a80a1e215d55ad496eb",
            "14bc80cfffab51ccbd718e49a5fa7419462512652019458a42bd2a941c7daaa3",
            "dd7198dce3b8322b96c1f7f9f485a986b2c3bc8938ea950d5e3a4e644041a6cf",
            "e76ca936b4f228cf883ad09e0aa0c02ff59dc49d93f5253b57712ca44a5c7dea",
            "4a2838c0434fd40ed30bac601d353ddf5cd4d5de2448d36711070aba248796b6",
            "7f87ebd33d11ca9664bb0dcadae08d3f0abf2e58f4b681b313ca0dbc0514cad3",
            "d70e5b20754a52ba72e2a95e942a8a2646fe6d25b896b9376fc7a357307b7da9",
        },
    }
    if path.read_text() not in (original, modified) and hashlib.sha256(
        path.read_bytes()
    ).hexdigest() not in previous.get(rel, ()):
        sys.exit("Refusing to overwrite " + rel)
    if path.read_text() != modified:
        path.write_text(modified)


file_patch(
    "runtime/ops/MoE.cpp",
    [
        (
            "void addExperts(metal::CommandGraph &graph,",
            """bool indexedGate(const MoePlan &plan, const BlockMoeWeights &weights, const MoeGroupParams &group) {
  static const auto flag = std::getenv("ENVDRAFT_INDEXED");
  if (!flag || flag[0] != '1' || flag[1] || !envdraft::expert.turbo ||
      plan.readsInPlace() || plan.tileRows() != 8 || group.rows != 16 ||
      !group.chained || group.streamed || group.shared_apart || weights.stream ||
      std::getenv("ENVDRAFT_SEPARATE") || std::getenv("ENVDRAFT_COMPACT")) return false;
  const auto shape = plan.shape();
  const auto af4 = quant_affine_format_of(4, 64);
  return shape.hiddenSize == 2048 && shape.expertIntermediateSize == 512 && shape.sharedSlices == 1 &&
         shape.expertsPerToken == 8 && compiledRouting(shape).activationSuffix.empty() &&
         weights.gate.routed.formatId == af4 && weights.up.routed.formatId == af4 &&
         weights.gate.shared.formatId == af4 && weights.up.shared.formatId == af4;
}

void addExperts(metal::CommandGraph &graph,""",
        ),
        (
            "    addGather(graph, buffers, plan);",
            "    if (!indexedGate(plan, weights, group)) addGather(graph, buffers, plan);",
        ),
        (
            "  const MoeGgufGateUpParams gateUpParams{",
            (
                "  const bool indexed = range == MOE_TILES_ALL && indexedGate(plan, weights, group);\n"
                "  const MoeGgufGateUpParams gateUpParams{"
            ),
        ),
        (
            "range, plan.readsInPlace() ? plan.rows() : 0,",
            "range, (indexed || plan.readsInPlace()) ? plan.rows() : 0,",
        ),
        (
            (
                "{plan.readsInPlace() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,\n"
                "               gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,\n"
                "               up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,\n"
                "               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes,\n"
                "               down.shared.plane0,"
            ),
            (
                "{(indexed || plan.readsInPlace()) ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,\n"
                "               gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,\n"
                "               up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,\n"
                "               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes,\n"
                "               down.shared.plane0,"
            ),
        ),
        (
            '#include "ops/MoE.hpp"',
            '#include "ops/MoE.hpp"\n#include "model/Expert.hpp"',
        ),
        (
            """  MoE::addRoutes(graph, buffers.input, weights.router, weights.sharedScalarGate, weights.selectionBias,
                 scratch.groupedInput, scratch.selectedExperts, scratch.routingWeights, rows, shape,
                 plan.configuration().router);""",
            """  static const auto join = std::getenv("ENVDRAFT_ROUTE");
  static const auto scores = std::getenv("ENVDRAFT_ROUTE_SCORES");
  const bool scoreEnabled = scores && scores[0] == '1' && !scores[1] &&
      weights.router.formatId == GGUF_FMT_BF16;
  const bool fusedRoute = (scoreEnabled || (join && join[0] == '1' && !join[1])) && lanes == 1 &&
      (rows == 8 || rows == 16) && group.chained && !group.streamed && !group.shared_apart &&
      shape.router == MoeRouter::Softmax && !shape.selectionBias && shape.sharedGate &&
      shape.sharedSlices == 1 && shape.expertsPerToken == 8 && shape.routerWidth() == 256 &&
      shape.hiddenSize == 2048 && shape.experts == 256;
  const bool scored = scoreEnabled && fusedRoute;
  if (scored)
    graph.add("envdraft_route_scores", {buffers.input, weights.router.plane0, scratch.groupedInput,
        weights.sharedScalarGate.plane0, scratch.routingWeights},
        GgufFloatParams{rows, 2048, {256,0}, {256,0}, {0,0}, 0},
        {32+rows,1,1}, {256,1,1});
  else if (fusedRoute)
    addGgufFloat(graph, buffers.input, weights.router, scratch.groupedInput, rows, 256, 0,
                 FloatOutput::Float32, plan.configuration().router);
  else
    MoE::addRoutes(graph, buffers.input, weights.router, weights.sharedScalarGate, weights.selectionBias,
                   scratch.groupedInput, scratch.selectedExperts, scratch.routingWeights, rows, shape,
                   plan.configuration().router);""",
        ),
        (
            "  graph.add(routingKernel(kernel, shape, &CompiledMoeRouting::slicesSuffix), std::move(grouping), group,",
            """  if (fusedRoute)
    grouping.insert(grouping.end(), {scratch.groupedInput, buffers.input, weights.sharedScalarGate.plane0,
                                      scratch.routingWeights});
  graph.add(fusedRoute ? "envdraft_route_verified"
                       : routingKernel(kernel, shape, &CompiledMoeRouting::slicesSuffix), std::move(grouping), group,""",
        ),
        (
            "(config.expertTile != MoeExpertTile::M8 && config.expertTile != MoeExpertTile::M32)",
            """(config.expertTile != MoeExpertTile::M8 && config.expertTile != MoeExpertTile::M32 &&
        !(config.expertTile == MoeExpertTile::M16 && shape.sharedSlices == 1 && rows == 16 &&
          shape.hiddenSize == 2048 && shape.expertIntermediateSize == 512 && shape.expertsPerToken == 8))""",
        ),
        (
            "  if (group.chained && range == MOE_TILES_ALL) {",
            """  // The grouping kernel fills both indirect grids. Keep its sorting,
  // counters and tensor extents fixed when comparing two dispatches.
  static const auto separate = std::getenv("ENVDRAFT_SEPARATE");
  const bool split = envdraft::expert.turbo && separate && separate[0] == '1' && !separate[1] &&
                     (group.rows == 8 || group.rows == 16) && plan.tileRows() == 8 &&
                     !group.streamed && !group.shared_apart && shape.sharedSlices == 1 &&
                     hidden == 2048 && intermediate == 512 && !plan.configuration().matrixTile;
  if (group.chained && range == MOE_TILES_ALL && !split) {
    static const auto small = std::getenv("ENVDRAFT_COMPACT");
    const auto af4 = quant_affine_format_of(4, 64);
    const bool compact = small && small[0] == '1' && !small[1] && envdraft::expert.turbo &&
                         (group.rows == 8 || group.rows == 16) && plan.tileRows() == 8 &&
                         (!plan.readsInPlace() || group.rows == 8) &&
                         hidden == 2048 && intermediate == 512 && !plan.configuration().matrixTile &&
                         shape.sharedSlices == 1 && !mixed && activation.empty() && slices.empty() &&
                         gate.routed.formatId == af4 && gate.shared.formatId == af4 &&
                         down.routed.formatId == af4 && down.shared.formatId == af4;""",
        ),
        (
            '    graph.add(kernel + (mixed ? "_chained_mixed" : "_chained") + slices + activation,',
            '    graph.add(indexed ? "moe_expert_gguf_m8_indexed" : compact ? "moe_expert_gguf_m8_compact" : kernel + (mixed ? "_chained_mixed" : "_chained") + slices + activation,',
        ),
        (
            "MoeGgufChainedParams{gateUpParams, downParams, MOE_CHAINED_POLLS}",
            "MoeGgufChainedParams{gateUpParams, downParams, envdraft::expert.active ? envdraft::expert.polls : MOE_CHAINED_POLLS}",
        ),
        (
            "{MOE_CONSTANT_DOWN_FORMAT1, downFormats[1]}});",
            """{MOE_CONSTANT_DOWN_FORMAT1, downFormats[1]}});
    static const auto gate = std::getenv("ENVDRAFT_GATE");
    static const auto column = std::getenv("ENVDRAFT_COLUMN");
    if (envdraft::expert.turbo && (group.rows == 8 || group.rows == 16) && plan.tileRows() == 8 && hidden == 2048 &&
        !plan.configuration().matrixTile && !mixed && shape.sharedSlices == 1 &&
        gateUpFormats[0] == quant_affine_format_of(4, 64) &&
        gateUpFormats[3] == gateUpFormats[0]) {
      uint32_t flags = group.rows == 8 && gate && gate[0] == '1' && !gate[1] ? 1u : 0u;
      if (column && column[0] == '1' && !column[1]) flags |= 0xed00u;
      static const auto stream = std::getenv("ENVDRAFT_STREAM");
      if (stream && stream[0] == '1' && !stream[1] && flags < 2) flags |= 0xed02u;
      static const auto overlap = std::getenv("ENVDRAFT_OVERLAP");
      if (overlap && flags < 2 && group.gate_up_columns == 16 && group.down_columns == 32 &&
          !group.streamed && !group.shared_apart && shape.expertIntermediateSize == 512) {
        const std::string_view value(overlap);
        const uint32_t lead = value == "4" ? 4 : value == "8" ? 8 : value == "16" ? 16 :
                              value == "24" ? 24 : value == "32" ? 32 : 0;
        if (lead) flags |= 0xba00u | (lead << 1);
      }
      static const auto mask = std::getenv("ENVDRAFT_READY_MASK");
      if (mask && mask[0] == '1' && !mask[1] && flags <= 1 && group.down_columns == 32)
        flags |= 0x10000u;
      if (flags) graph.specialize({{MOE_CONSTANT_DOWN_COLUMN_TILES, flags}});
    }""",
        ),
        (
            "{lanes ? shape.routerWidth() : MOE_GROUP_THREADS, 1, 1});",
            """{lanes ? shape.routerWidth() : MOE_GROUP_THREADS, 1, 1});
  if (lanes) {
    const bool reorder = group.chained && !group.streamed && !group.shared_apart &&
        group.rows <= 8 && group.tile_rows >= group.rows && envdraft::expert.active;
    static const auto first = std::getenv("ENVDRAFT_HEAVY16");
    static const auto tiers = std::getenv("ENVDRAFT_TIERS16");
    const uint32_t wideOrder = tiers && tiers[0]=='1' && !tiers[1] ? 4u :
        first && first[0]=='1' && !first[1] ? 2u : 1u;
    // Order whole experts. A second tile must stay adjacent to its first
    // tile, even if it has only one or two rows.
    const bool wide = envdraft::expert.turbo && lanes == 1 && group.rows == 16 &&
        group.tile_rows == 8 && group.chained && !group.streamed && !group.shared_apart &&
        shape.hiddenSize == 2048 && shape.expertIntermediateSize == 512 &&
        shape.sharedSlices == 1 && shape.expertsPerToken == 8 && shape.experts == 256;
    const uint32_t order = reorder ? envdraft::expert.order : wide ? wideOrder : 1u;
    graph.specialize({{0, order | (scored ? 256u : 0u)}});
  }
  if (lanes && envdraft::expert.histogram)
    graph.host([path = envdraft::expert.histogram, count = scratch.tileCount,
                desc = scratch.tileDescriptors, experts = shape.experts] {
      envdraft::recordTiles<MoeTileDescriptor>(path, count, desc, experts);
    });""",
        ),
    ],
)
file_patch(
    "runtime/metal/kernels/shared/gguf_float.metal",
    [
        (
            "GGUF_FLOAT_KERNEL(gguf_float_bf16_f32, bfloat, float)",
            "GGUF_FLOAT_KERNEL(gguf_float_bf16_f32, bfloat, float)\n"
            + (root / "native/RouteScores.inc").read_text(),
        )
    ],
)
# Use the otherwise unused w component of the resident-only prefix scan.
# The grouped input, route map and output row addresses stay in their native order.
file_patch(
    "runtime/metal/kernels/shared/moe.metal",
    [
        (
            "MOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)",
            (root / "native/Route.inc").read_text()
            + "\nMOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)",
        ),
        (
            '#include "metal/abi/KernelABI.h"',
            """#include "metal/abi/KernelABI.h"
constant uint kEnvOrder [[function_constant(0)]];
constant uint kEnvSchedule = is_function_constant_defined(kEnvOrder) ? kEnvOrder & 255u : 0u;
constant bool kEnvScored = is_function_constant_defined(kEnvOrder) && (kEnvOrder & 256u);""",
        ),
        (
            "  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);",
            """  // Resident chained passes only. Prefix sums count tiles per expert.
  // Reuse the absent-expert counters for the two-row and first partitions.
  const bool ordered = Verified && kEnvSchedule >= 2;
  const bool tiers = ordered && kEnvSchedule == 4;
  const bool heavy_first = kEnvSchedule != 3;
  const bool front = ordered && ((count > 2) == heavy_first);
  const bool middle = tiers && count == 2;
  const uint4 own = ordered ? uint4(expert_tiles, middle, count, front ? expert_tiles : 0u)
                            : absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);""",
        ),
        (
            "  const uint tile_offset = absent ? resident + prefix.y : prefix.x;",
            """  const uint shared_start = ordered && heavy_first ? 0u : total.x;
  const uint routed_start = ordered && heavy_first ? Shared * shared_tiles : 0u;
  const uint middle_count = total.y;
  const uint middle_prefix = prefix.y;
  if (ordered) total.y = 0;
  const uint tail = total.w + middle_count + prefix.x - prefix.w - middle_prefix;
  const uint rank = front ? prefix.w : middle ? total.w + middle_prefix : tail;
  const uint tile_offset = ordered ? routed_start + rank : (absent ? resident + prefix.y : prefix.x);""",
        ),
        (
            "tiles[total.x + slice * shared_tiles + tile]",
            "tiles[shared_start + slice * shared_tiles + tile]",
        ),
    ],
)
shader = s / "runtime/metal/kernels/decode/envdraft.metal"
content = (
    (root / "native/Tree.metal")
    .read_text()
    .replace('#include "Tree.inc"', (root / "native/Tree.inc").read_text())
)
if not shader.exists() or shader.read_text() != content:
    shader.write_text(content)

file_patch(
    "runtime/ops/DraftSelector.cpp",
    [
        (
            '#include "ops/DraftSelector.hpp"',
            '#include "ops/DraftSelector.hpp"\n#include "model/Expert.hpp"',
        ),
        (
            '  graph.add("draft_select_tree",',
            """  if (envdraft::branchModel && count == 1 && positions == 7 && softcap == 0 &&
      tree.children[0] == 4 && tree.depth[0] >= 7 && !tree.chain[0] && tree.temperature[0] == 0) {
    graph.add("envdraft_ancestors",
              {buffers.candidates, buffers.unary, buffers.partialValues, buffers.treeTokens, buffers.trees,
               buffers.treeScores, buffers.treeSizes, buffers.treeCaps, *envdraft::branchModel}, tree,
              {1,1,1}, {128,1,1});
    return;
  }
  if (envdraft::window && count == 1 && positions == 7 && softcap == 0 &&
      tree.children[0] && tree.children[0] <= 4 && tree.depth[0] >= 7 &&
      !tree.chain[0] && tree.temperature[0] == 0) {
    graph.add("envdraft_pointer",
              {buffers.candidates, buffers.unary, buffers.partialValues, buffers.treeTokens, buffers.trees,
               buffers.treeScores, buffers.treeSizes, buffers.treeCaps}, tree, {1,1,1}, {128,1,1});
    graph.alsoBind(*envdraft::window);
    return;
  }
  if (envdraft::grow && count == 1 && positions == 7 && softcap == 0 &&
      tree.children[0] && tree.depth[0] >= 7 && !tree.chain[0] && tree.temperature[0] == 0) {
    graph.add("envdraft_grow",
              {buffers.candidates, buffers.unary, buffers.partialValues, buffers.treeTokens, buffers.trees,
               buffers.treeScores, buffers.treeSizes, buffers.treeCaps}, tree, {1,1,1}, {128,1,1});
    return;
  }
  graph.add("draft_select_tree",""",
        ),
    ],
)

file_patch(
    "runtime/metal/kernels/decode/sampling.metal",
    [
        (
            "kernel void draft_select_tree(",
            (root / "native/Pointer.inc").read_text()
            + (root / "native/Pointer.metal").read_text()
            + (root / "native/Ancestors.metal").read_text()
            + (root / "native/Graft.metal").read_text()
            + (root / "native/History.metal").read_text()
            + "\nkernel void draft_select_tree(",
        )
    ],
)

direct = s / "runtime/metal/kernels/decode/envdraft_direct.metal"
source = (
    (root / "native/Direct.metal")
    .read_text()
    .replace('#include "Direct.inc"', (root / "native/Direct.inc").read_text())
)
if not direct.exists() or direct.read_text() != source:
    direct.write_text(source)


# Function constant 5 is local to the register decode pipelines. The original
# and fused entry points use slots 0..2 for formats and 4 for their epilogue.
file_patch(
    "runtime/ops/Linear.hpp",
    [
        (
            "  PreparedInput prepared{};\n};",
            "  PreparedInput prepared{};\n  bool lowTable = false;\n};",
        )
    ],
)
file_patch(
    "runtime/ops/Weights.hpp",
    [
        (
            "  metal::MetalBuffer norms{};",
            "  metal::MetalBuffer norms{};\n  metal::MetalBuffer sg16{};",
        ),
        (
            "  [[nodiscard]] const BlockWeights &blocks() const noexcept { return weights_; }",
            """  [[nodiscard]] BlockWeights &packingBlocks() noexcept { return weights_; }
  [[nodiscard]] const BlockWeights &blocks() const noexcept { return weights_; }""",
        ),
    ],
)
file_patch(
    "runtime/model/ModelFactory.cpp",
    [
        (
            '#include "ModelFactory.hpp"',
            '#include "ModelFactory.hpp"\n#include "Pack.hpp"\n#include <cstdio>\n#include <cstdlib>',
        ),
        (
            "  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);",
            (root / "native/Pack.inc").read_text()
            + "  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);",
        ),
    ],
)
file_patch(
    "runtime/ops/LinearGguf.cpp",
    [
        ('#include "Linear.hpp"', '#include "Linear.hpp"\n#include "model/Expert.hpp"'),
        (
            "config_.splits > 1 ? uint64_t{n / GGUF_TILE_COLUMNS} * sizeof(uint32_t) : 0};",
            """config_.splits > 1 ? uint64_t{n / GGUF_TILE_COLUMNS} * sizeof(uint32_t) *
                ((n == 256 && k == 8192 && config_.splits == 16 && [] {
                  static const auto flag = std::getenv("ENVDRAFT_NARROW_SUM");
                  return flag && flag[0] == '1' && !flag[1];
                }()) ? 4u : 1u) : 0};""",
        ),
        (
            '  if (b.prepared.layout != LinearInput::Table16 || !b.prepared.source.sameView(b.input))\n    graph.add("decode_linear_gguf_prepare"',
            """  static const auto stageFlag = std::getenv("ENVDRAFT_STAGE_INPUT");
  static const auto regFlag = std::getenv("ENVDRAFT_REGISTER_INPUT");
  static const auto reg16 = std::getenv("ENVDRAFT_REGISTER16");
  static const auto stage16 = std::getenv("ENVDRAFT_STAGE16");
  const auto reg = lanes == 2 ? reg16 : regFlag;
  const auto stage = lanes == 2 ? stage16 : stageFlag;
  const bool regInput = reg && reg[0] == '1' && !reg[1];
  const bool stageInput = (regInput || (stage && stage[0] == '1' && !stage[1])) &&
      envdraft::expert.turbo && (w.rows == 8 || w.rows == 16) && w.rows == 8 * lanes && !gate &&
      (!b.lowTable || (regInput && lanes == 1)) &&
      k == 8192 && n == 256 && config.splits == 16 && segments.size() == 1 &&
      segments[0].outputSize == n && segments[0].formatId == quant_affine_format_of(4, 64) &&
      (b.prepared.layout != LinearInput::Table16 || !b.prepared.source.sameView(b.input));
  if (!stageInput && (b.prepared.layout != LinearInput::Table16 || !b.prepared.source.sameView(b.input)))
    graph.add("decode_linear_gguf_prepare\"""",
        ),
        (
            '  const std::string suffix = "_l" + std::to_string(lanes);\n  const auto [partials, counters] = splitScratch(b, config.splits);',
            """  const std::string suffix = "_l" + std::to_string(lanes);
  const auto [partials, counters] = splitScratch(b, config.splits);
  const auto rowMode = [&](std::span<const QuantizedSegment> tensors) {
    if (stageInput) return regInput ? 13u : 12u;
    static const auto enabled = [](const char *name) {
      const auto value = std::getenv(name);
      return value && value[0] == '1' && !value[1];
    };
    static const auto mode = enabled("ENVDRAFT_TEAM16") ? 4u : enabled("ENVDRAFT_PAIR16") ? 3u : 0u;
    static const auto thin = enabled("ENVDRAFT_GRID16") ? 7u : enabled("ENVDRAFT_GRID32") ? 6u : 0u;
    static const auto eight = enabled("ENVDRAFT_LOCAL_EIGHT");
    static const auto narrow = enabled("ENVDRAFT_NARROW_SUM");
    if (envdraft::expert.turbo && (lanes == 1 || lanes == 2) &&
        std::any_of(tensors.begin(), tensors.end(), [](const auto &s) { return bool(s.sg16); }) &&
        std::all_of(tensors.begin(), tensors.end(), [](const auto &s) {
          return s.formatId != quant_affine_format_of(4, 64) || s.sg16;
        })) return 8u;
    if (eight && envdraft::expert.turbo && lanes == 1 && !b.lowTable && config.splits == 8 &&
        tensors.size() == 1 && tensors.front().formatId == quant_affine_format_of(4, 64))
      return 10u;
    if (narrow && envdraft::expert.turbo && lanes == 1 && !b.lowTable && config.splits == 16 &&
        tensors.size() == 1 && n == 256 && k == 8192 && tensors.front().outputSize == n &&
        tensors.front().formatId == quant_affine_format_of(4, 64))
      return 11u;
    if (thin && envdraft::expert.turbo && lanes == 1 && !b.lowTable && tensors.size() == 1 &&
        tensors.front().outputSize <= 2048 && tensors.front().formatId == quant_affine_format_of(4, 64))
      return thin;
    return envdraft::expert.turbo && lanes == 2 && mode &&
           std::all_of(tensors.begin(), tensors.end(), [](const QuantizedSegment &s) {
             return s.formatId == quant_affine_format_of(4, 64);
           }) ? mode : 0u;
  };
  const auto direct = [&](std::span<const QuantizedSegment> tensors) {
    if (!envdraft::expert.turbo || (lanes != 1 && lanes != 2)) return;
    if (std::any_of(tensors.begin(), tensors.end(), [](const QuantizedSegment &s) {
          return s.formatId == quant_affine_format_of(4, 64);
        })) {
      static const auto span = std::getenv("ENVDRAFT_SPAN");
      static const auto shuffle = std::getenv("ENVDRAFT_SHUFFLE");
      static const auto fixed = std::getenv("ENVDRAFT_FIXED_SPLITS");
      static const auto local = std::getenv("ENVDRAFT_LOCAL_SUM");
      if (fixed && fixed[0] == '1' && !fixed[1])
        graph.specialize({{6, config.splits}});
      const auto mode = rowMode(tensors);
      graph.specialize({{5, mode ? mode :
                             lanes == 1 && !b.lowTable && config.splits == 2 &&
                             local && local[0] == '1' && !local[1] &&
                             std::all_of(tensors.begin(), tensors.end(), [](const auto &s) {
                               return s.formatId == quant_affine_format_of(4, 64);
                             }) ? 9u :
                             lanes == 1 && shuffle && shuffle[0] == '1' && !shuffle[1] ? 5u :
                             lanes == 1 && span && span[0] == '1' && !span[1] ? 2u : 1u}});
    }
  };""",
        ),
        (
            "{segmentColumns(p) / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});",
            (
                "{segmentColumns(p) / GGUF_TILE_COLUMNS, config.splits * (rowMode(segments) == 3 ? 2u : 1u), 1}, "
                "{GGUF_REGISTER_THREADS * (rowMode(segments) == 4 ? 2u : 1u), 1, 1});"
            ),
        ),
        (
            "    specializeFormats(graph, order);\n    return;\n  }\n  const auto tensor =",
            "    specializeFormats(graph, order);\n    direct(segments);\n    return;\n  }\n  const auto tensor =",
        ),
        (
            "              {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_REGISTER_THREADS, 1, 1});\n    specializeEpilogue(graph, epilogue, plan.destination());",
            """              {s.outputSize / GGUF_TILE_COLUMNS * grids, layout == 10 ? 4u : config.splits * (layout == 3 ? 2u : 1u), 1},
              {GGUF_REGISTER_THREADS * (layout == 4 || layout == 10 ? 2u : 1u) / grids, 1, 1});
    specializeEpilogue(graph, epilogue, plan.destination());
    direct({&s, 1});
    if (b.lowTable) {
      if (w.rows != 8 || k != 8192 || n != 256 || config.splits <= 1 || segments.size() != 1)
        throw std::invalid_argument("invalid hyper low table");
      requireBytes(b.output, tableBytes(n, w.rows) + tableSumsBytes(LinearInput::Table16, n, w.rows),
                   "hyper low table and sums");
      graph.specialize({{7, 1u}});
    }""",
        ),
        (
            '    graph.add("gguf_decode_sg_fused" + suffix,',
            """    if (rowMode(segments) == 8)
      for (size_t i = 0; i < 3; ++i) {
        const auto &s = *order[std::min(i, order.size() - 1)];
        if (s.sg16) bindings[2 + 3 * i] = s.sg16;
      }
    graph.add("gguf_decode_sg_fused" + suffix,""",
        ),
        (
            "{b.scratch.input, b.scratch.sums, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux},",
            "{stageInput ? b.input : b.scratch.input, b.scratch.sums, layout == 8 ? s.sg16 : s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux},",
        ),
        (
            '    graph.add(std::string("gguf_decode_sg_") + s.name() + suffix,',
            """    const auto layout = rowMode({&s, 1});
    const uint32_t grids = layout == 6 ? 2u : (layout == 7 || layout == 11) ? 4u : 1u;
    graph.add(std::string("gguf_decode_sg_") + s.name() + suffix,""",
        ),
    ],
)
file_patch(
    "runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal",
    [
        (
            "namespace gguf_sg {",
            """namespace gguf_sg {
constant uint kEnvDirect [[function_constant(5)]];
constant uint kEnvSplits [[function_constant(6)]];
constant uint kEnvLow [[function_constant(7)]];
constant bool kEnvPair = is_function_constant_defined(kEnvDirect) && kEnvDirect == 3u;
constant bool kEnvTeam = is_function_constant_defined(kEnvDirect) && kEnvDirect == 4u;
constant bool kEnvShuffle = is_function_constant_defined(kEnvDirect) && kEnvDirect == 5u;
constant bool kEnvNarrow = is_function_constant_defined(kEnvDirect) && kEnvDirect == 11u;
constant uint kEnvGrids = !is_function_constant_defined(kEnvDirect) ? 1u :
                          kEnvDirect == 6u ? 2u : (kEnvDirect == 7u || kEnvNarrow) ? 4u : 1u;
constant bool kEnvPacked = is_function_constant_defined(kEnvDirect) && kEnvDirect == 8u;
constant bool kEnvLocal = is_function_constant_defined(kEnvDirect) && kEnvDirect == 9u;
constant bool kEnvEight = is_function_constant_defined(kEnvDirect) && kEnvDirect == 10u;
constant bool kEnvStage = is_function_constant_defined(kEnvDirect) && kEnvDirect == 12u;
constant bool kEnvReg = is_function_constant_defined(kEnvDirect) && kEnvDirect == 13u;
constant bool kEnvRead = kEnvStage || kEnvReg || kEnvEight || kEnvLocal || kEnvPair || kEnvTeam || kEnvShuffle || kEnvPacked || kEnvGrids != 1u ||
                         (is_function_constant_defined(kEnvDirect) && kEnvDirect == 1u);
"""
            + (root / "native/RegisterInput.inc").read_text(),
        ),
        (
            "  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {",
            """  uint packAt = ((base / 16u) * spans + span) * 32u + lane;
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
    if constexpr (is_same_v<F, FmtAF4G64>) {
      if (kEnvPacked) {
        const uint4 v = reinterpret_cast<device const uint4 *>(w0)[packAt];
        packAt += 32u;
        ch[0][0] = v.x; ch[0][1] = v.y;
        ch[1][0] = v.z; ch[1][1] = v.w;
        return;
      }
    }""",
        ),
        (
            "threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>];",
            "threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kCoefs<F>]; threadgroup float2 localTile[512];",
        ),
        (
            "lane, lut, coefs, &arrival);",
            "lane, lut, gguf_sg::kEnvEight || (gguf_sg::kEnvStage && L == 2) ? reinterpret_cast<threadgroup gguf_sg::Coef<F> *>(localTile) : coefs, &arrival);",
        ),
        (
            "  const uint units = spans / S::UnitSpans;",
            """  // Both K partitions of 32 columns run together. Grid Y now
  // selects the half tile, while each pair of SIMD groups owns one split.
  const bool localSum = kEnvLocal && L == 1 && !Mix && is_same_v<F, FmtAF4G64> && splits == 2 &&
                        !(is_function_constant_defined(kEnvLow) && kEnvLow == 1u);
  if (localSum) {
    const uint halfTile = tg.y;
    tg.y = sg >> 1;
    sg = halfTile * 2u + (sg & 1u);
  }
  // Direct, single-segment AF4 only. One 16-column fragment per
  // threadgroup and one original K partition per SIMD group.
  if (kEnvEight) {
    const uint tileIndex = tg.y;
    tg.y = sg;
    sg = tileIndex;
  }
  // Each smaller group owns a distinct set of 16-column fragments.
  // Keep the original partial layout, split count, and one counter per 64 columns.
  if (kEnvGrids > 1) {
    sg += (tg.x % kEnvGrids) * (4u / kEnvGrids);
    tg.x /= kEnvGrids;
  }
  // The upper eight rows can run on a second y group, or on the
  // second four simdgroups of the same group. Keep the K-split order.
  const bool paired = L == 2 && (kEnvPair || kEnvTeam);
  const uint tileRow = !paired ? 0u : kEnvTeam ? sg >> 2 : (tg.y & 1u);
  if (paired) {
    if (kEnvTeam) sg &= 3u;
    else tg.y >>= 1;
    table += tileRow * 8 * K;
    sums += tileRow * table16_sums_per_tile(K);
  }
  const uint units = spans / S::UnitSpans;""",
        ),
        (
            "        for (uint r = 0; r < L; ++r) {\n          const vec<bfloat, 8> bq",
            (
                "        for (uint r = 0; r < L; ++r) {\n"
                "          if (paired && r) continue;\n          const vec<bfloat, 8> bq"
            ),
        ),
        (
            "for (uint i = 0; i < 2; ++i) take(r * 8 + fn + i,",
            "for (uint i = 0; i < 2; ++i) if (!paired || !r) take((tileRow + r) * 8 + fn + i,",
        ),
        (
            "  if (splits == 1) {",
            """  if (kEnvEight) {
    static_assert(512 * sizeof(Coef<FmtAF4G64>) >= 1024 * sizeof(float));
    threadgroup float *tile = reinterpret_cast<threadgroup float *>(coefs);
    each([&](uint row, uint column, float v) {
      tile[tg.y * 128 + row * 16 + (column & 15u)] = v;
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
      float value = 0.0f;
#pragma unroll
      for (uint i = 0; i < 8; ++i) value = value + tile[i * 128 + tid];
      store(tid / 16, sg * 16 + (tid & 15u), value);
    }
    return;
  }
  if (localSum) {
    // Direct AF4 reads leave the entire coefficient array unused. Only the
    // high partition spills. Keep split_sums' FP32 order, including +0.
    static_assert(kCoefs<FmtAF4G64> * sizeof(Coef<FmtAF4G64>) >= 256 * sizeof(float));
    threadgroup float *high = reinterpret_cast<threadgroup float *>(coefs);
    if (tg.y) each([&](uint row, uint column, float v) {
      high[row * 32 + (column & 31u)] = v;
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tg.y) each([&](uint row, uint column, float v) {
      store(row, column, (0.0f + v) + high[row * 32 + (column & 31u)]);
    });
    return;
  }
  if (splits == 1) {""",
        ),
        (
            "if (!split_arrive_last(counter, splits, tid, arrival)) return;",
            """if (kEnvNarrow) {
    // One SIMD group per 16-column fragment. Index both partials and
    // output relative to the fragment and use one counter per fragment.
    const uint offset = sg * GGUF_REGISTER_COLUMNS;
    device atomic_uint *arrivals = counters + (column0 + offset) / GGUF_REGISTER_COLUMNS;
    if (!split_arrive_last_simdgroup(arrivals, splits, lane)) return;
    const auto at = [&](uint s, uint row, uint col, uint) { return partial(s, row, offset + col); };
    split_add<16, 8, 32>(splits, 8, lane, at, [&](uint row, uint col, float v) {
      store(row, offset + col, v);
    });
    split_release(arrivals, lane);
    return;
  }
  if (!split_arrive_last(counter, (kEnvPair ? 2u : kEnvGrids) * splits, tid, arrival)) return;
  if constexpr (L == 1) {
    if (kEnvGrids > 1) {
      // The last group reduces both halves of the original tile in split order.
      const auto at = [&](uint s, uint row, uint col, uint) { return partial(s, row, col); };
      if (kEnvGrids == 2) split_add<64, 8, 64>(splits, 8, tid, at, store);
      else split_add<64, 8, 32>(splits, 8, tid, at, store);
      split_release(counter, tid);
      return;
    }
  }""",
        ),
        (
            "template <class F, uint L>\ninline void decode",
            "template <class F, uint L, bool Mix = false>\ninline void decode",
        ),
        (
            "                   threadgroup uint *arrival) {",
            "                   threadgroup uint *arrival, threadgroup bfloat *park = nullptr) {",
        ),
        (
            "  const uint base = tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS,",
            """  const uint base = Mix ? sg * 2048 + tg.x * GGUF_REGISTER_COLUMNS
                        : tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS,""",
        ),
        (
            "  if (splits == 1) {\n    each(store);",
            """  if constexpr (Mix) {
    each([&](uint row, uint column, float v) {
      park[(sg * 8 + row) * 32 + column % 16] = bfloat(v);
    });
    return;
  }
  if (splits == 1) {
    each(store);""",
        ),
        (
            "} // namespace gguf_sg",
            "} // namespace gguf_sg\n\n"
            + (root / "native/HyperTable.inc").read_text()
            + "\n"
            + (root / "native/HyperMix.inc").read_text(),
        ),
        (
            "  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(",
            (root / "native/HyperLow.inc").read_text()
            + """  if (L == 2 && kEnvTeam) {
    split_add<GGUF_TILE_COLUMNS, 16, 256>(
        splits, 16, tid, [&](uint s, uint row, uint column, uint) { return partial(s, row, column); }, store);
    split_release(counter, tid);
    return;
  }
"""
            + "  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(",
        ),
        (
            "groups = K / 32, splits = p.splits;",
            (
                "groups = K / 32, splits = is_function_constant_defined(kEnvSplits) && kEnvSplits > 0 ? "
                "kEnvSplits : p.splits;"
            ),
        ),
        (
            "  float2 acc[L][2];\n#pragma unroll",
            "  float2 acc[L][2];\n"
            "  if (is_function_constant_defined(kEnvDirect) && kEnvDirect == 2u && "
            "L == 1 && is_same_v<F, FmtAF4G64>) {\n"
            + (root / "native/DenseSpan.inc").read_text()
            + "  } else {\n#pragma unroll",
        ),
        (
            "  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;",
            "  }\n  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;",
        ),
        (
            "    constexpr uint I = (NC * S::J + 31) / 32;",
            """    constexpr bool affine64 = is_same_v<F, FmtAF4G64> && (L == 1 || L == 2);
    // Four 64-input spans x 16 columns. Two packed scale/bias words
    // per lane cover all 64 entries, without threadgroup staging.
    uint packed[2] = {};
    if (kEnvShuffle && affine64) {
      static_assert(Shape<FmtAF4G64>::J == 4 && NC == 16);
#pragma unroll
      for (uint i = 0; i < 2; ++i)
        packed[i] = coefficient_source<FmtAF4G64>(w0, w1, meta, plane_tile, groups,
                                                   plane_row + (lane & 15), u, 2 * i + (lane >> 4)).meta;
    }
    if (!(kEnvRead && affine64)) {
    constexpr uint I = (NC * S::J + 31) / 32;""",
        ),
        (
            "      if (more) load(nxt);",
            "      if (more) load(nxt);\n"
            + (root / "native/StageInput.inc").read_text()
            + "      float firstSum[L] = {};\n",
        ),
        (
            """const vec<bfloat, 8> bq = xt[span * (GGUF_TABLE16_SPAN_VALUES / 8) + (r * K + (8 * q + fm) * 4 + c)];
          float2 sum = float2(0), seed[S::CG];
          if ((S::HasMin || S::Seeded) && S::CG == 1 && closes) {""",
            """const bool regInput = kEnvReg && affine64 && !Mix;
          float2 sum = float2(0), seed[S::CG];
          const vec<bfloat, 8> bq = regInput
              ? env_register_input(table + span * 64, K, fm, fn + r * 8, q, firstSum[r], sum)
              : stage ? reinterpret_cast<threadgroup vec<bfloat, 8> *>(tile)[80 * r + q * 41 + fm * 5 + c]
                      : xt[span * (GGUF_TABLE16_SPAN_VALUES / 8) + (r * K + (8 * q + fm) * 4 + c)];
          if (stage && closes) {
            threadgroup float2 *parts = reinterpret_cast<threadgroup float2 *>(totals) + 8 * r;
            sum = parts[c + 4] + parts[c];
          } else if (!regInput && (S::HasMin || S::Seeded) && S::CG == 1 && closes) {""",
        ),
        (
            "    simdgroup_barrier(mem_flags::mem_threadgroup);\n#pragma unroll\n    for (uint us",
            "    simdgroup_barrier(mem_flags::mem_threadgroup);\n    }\n#pragma unroll\n    for (uint us",
        ),
        (
            "          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];",
            """          for (uint h = 0; h < S::CG; ++h) {
            // AF4G64 has exactly one coefficient per 64-input span.
            if (kEnvShuffle && affine64) {
              CoefSource<FmtAF4G64> src;
              src.meta = simd_shuffle(packed[us >> 1], ushort(16 * (us & 1) + 8 * nf + fm));
              if constexpr (affine64) cs[h][nf] = coefficient<FmtAF4G64>(src, u, us);
            } else if (kEnvRead && affine64) {
              const auto source = coefficient_source<F>(w0, w1, meta, plane_tile, groups, plane_row + nf * 8 + fm, u, us);
              cs[h][nf] = coefficient<F>(source, u, us);
            } else {
              cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];
            }
          }""",
        ),
    ],
)

# The staged chained kernel has no down-column multiplier. Its spare
# constant selects the gate and paired-column paths independently.
file_patch(
    "runtime/metal/kernels/common/moe_gguf_expert_tile.h",
    [
        (
            "// noinline and row_at's by-value captures",
            "constant uint kMoeDownColumnTiles [[function_constant(MOE_CONSTANT_DOWN_COLUMN_TILES)]];\n"
            + (root / "native/ExpertGate.inc").read_text()
            + (root / "native/ColumnPair.inc").read_text()
            + (root / "native/ColumnStream.inc").read_text()
            + "\n// noinline and row_at's by-value captures",
        ),
        (
            "uint Projection, bool Chained = false, class Store,",
            "uint Projection, bool Chained = false, bool Compact = false, class Store,",
        ),
        (
            "  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;",
            "  threadgroup half *my = stage + simd_group * (Compact ? 256u : kStagedSimdgroupStage);",
        ),
        (
            "  const auto run = [&](auto rows) {",
            """  if constexpr (Compact) {
    static_assert(Rows == 8 && Projection == 2 && Chained);
    envdraft_gate8<512>(x, s, scale, origin, my, simd_lane, tile.rows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane,
            float(park[row * GGUF_STAGED_COLUMNS + simd_lane]));
    return;
  }
  const auto run = [&](auto rows) {""",
        ),
        (
            "  formats(s.format, [&](auto f) {\n    column_dot_rows",
            """  if (is_function_constant_defined(kMoeDownColumnTiles) &&
      (kMoeDownColumnTiles & ~1u) == 0xed00u && s.format == FmtAF4G64::Id && (K == 2048 || K == 512)) {
    if (rows == 1) return envdraft_column_pair<1>(row_at, K, s, column, table, sums);
    if (rows == 2) return envdraft_column_pair<2>(row_at, K, s, column, table, sums);
  }
  if (is_function_constant_defined(kMoeDownColumnTiles) &&
      (kMoeDownColumnTiles & ~1u) == 0xed02u && s.format == FmtAF4G64::Id && (K == 2048 || K == 512)) {
    if (rows == 1) return envdraft_column_stream<1>(row_at, K, s, column, table, sums);
    if (rows == 2) return envdraft_column_stream<2>(row_at, K, s, column, table, sums);
  }
  formats(s.format, [&](auto f) {
    column_dot_rows""",
        ),
    ],
)
file_patch(
    "runtime/metal/kernels/shared/moe_gguf.metal",
    [
        (
            "  if (i < G * live) {",
            """  const bool maskReady = is_function_constant_defined(kMoeDownColumnTiles) &&
      (kMoeDownColumnTiles & 0x10000u) != 0;
  if (i < G * live) {""",
        ),
        (
            "    if (!split_arrive_last(tile, G, thread_index, arrival)) return;",
            """    if (!split_arrive_last(tile, G, thread_index, arrival)) return;
    if (maskReady) {
      // Each of the 32 consumers may abandon only its own column.
      // The last producer takes ownership of all previously abandoned bits.
      if (thread_index == 0)
        marks[0] = atomic_exchange_explicit(tile + 1, ~0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint work = marks[0]; work; work &= work - 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        down(ctz(work), y);
      }
      return;
    }""",
        ),
        (
            "  device atomic_uint *mark = counters + y * moe_chained_tile_words(D) + 1 + x;",
            """  device atomic_uint *mark = counters + y * moe_chained_tile_words(D) + 1 + (maskReady ? 0 : x);
  if (maskReady) {
    // Before our one and only fetch_or, no other consumer can set our bit.
    if (thread_index == 0) {
      const uint bit = 1u << x;
      bool ready = false;
      for (uint poll = 0; poll < p.polls && !ready; ++poll)
        ready = (atomic_load_explicit(mark, memory_order_relaxed) & bit) != 0;
      arrival[0] = ready || (atomic_fetch_or_explicit(mark, bit, memory_order_relaxed) & bit) != 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!arrival[0]) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    down(x, y);
    return;
  }""",
        ),
        (
            "// Gate/up and down in one dispatch.",
            (root / "native/Overlap.inc").read_text()
            + "\n// Gate/up and down in one dispatch.",
        ),
        (
            "    uint i [[threadgroup_position_in_grid]], uint thread_index",
            "    uint physical [[threadgroup_position_in_grid]], uint thread_index",
        ),
        (
            "  const uint live = tile_count[0];",
            """  const uint live = tile_count[0];
  uint i = physical;
  if (is_function_constant_defined(kMoeDownColumnTiles) &&
      (kMoeDownColumnTiles & 0xff00u) == 0xba00u && G == 16 && D == 32)
    i = envdraft_overlap(physical, live, (kMoeDownColumnTiles >> 1) & 63u);""",
        ),
        (
            'MOE_CHAINED_INSTANCES("moe_expert_gguf_m8", 8, false)',
            """MOE_CHAINED_INSTANCES("moe_expert_gguf_m8", 8, false)
template [[host_name("moe_expert_gguf_m16_chained")]] kernel MoeExpertGgufChainedKernel
    moe_expert_gguf_chained<16, 1, 1, MoeSiluGate, false>;
template [[host_name("moe_expert_gguf_m16_chained_mixed")]] kernel MoeExpertGgufChainedKernel
    moe_expert_gguf_chained<16, 2, 1, MoeSiluGate, false>;
template [[host_name("moe_expert_gguf_m8_compact")]] kernel MoeExpertGgufChainedKernel
    moe_expert_gguf_chained<8, 1, 1, MoeSiluGate, false, true>;
template [[host_name("moe_expert_gguf_m8_indexed")]] kernel MoeExpertGgufChainedKernel
    moe_expert_gguf_chained<8, 1, 1, MoeSiluGate, false, false, true>;""",
        ),
        (
            "constant uint kMoeDownColumnTiles [[function_constant(MOE_CONSTANT_DOWN_COLUMN_TILES)]];\n",
            "",
        ),
        (
            "class Activation, bool Matrix>\nkernel void moe_expert_gguf_chained",
            "class Activation, bool Matrix, bool Compact = false, bool Indexed = false>\nkernel void moe_expert_gguf_chained",
        ),
        (
            "class Activation, class Output>\ninline void moe_gguf_gate_up_tile",
            "class Activation, bool Compact = false, bool Indexed = false, class Output>\ninline void moe_gguf_gate_up_tile",
        ),
        (
            "return p.input_rows ? input_row(row) : row;",
            "return !Indexed && p.input_rows ? input_row(row) : row;",
        ),
        (
            "moe_live_rows<Rows>(p.input_rows ? p.input_rows : tile.rows, run);",
            "moe_live_rows<Rows>(!Indexed && p.input_rows ? p.input_rows : tile.rows, run);",
        ),
        (
            "  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;\n  threadgroup bfloat *gate",
            "  threadgroup half *my = stage + simd_group * (Compact ? 256u : kStagedSimdgroupStage);\n  threadgroup bfloat *gate",
        ),
        (
            "    moe_formats<4>()(w.segment.format, [&](auto f) {\n      moe_gate_up_staged",
            """    if constexpr (Indexed) {
      static_assert(R == 8 && Rows == 8);
      const uint a = sgmatrix::lane_map(simd_lane).fn;
      const uint2 source(input_row(min(a, tile.rows - 1)), input_row(min(a + 1, tile.rows - 1)));
      envdraft_gate8<2048, true>(x, w.segment, w.scale, origin, my, simd_lane, tile.rows, source);
    } else if constexpr (Compact) {
      static_assert(R == 8 && Rows == 8);
      envdraft_gate8(x, w.segment, w.scale, origin, my, simd_lane, p.input_rows ? p.input_rows : tile.rows);
    } else moe_formats<4>()(w.segment.format, [&](auto f) {
      moe_gate_up_staged""",
        ),
        (
            "stage[Matrix ? kMoeMatrixStage : kStagedStages]",
            "stage[Compact ? 512 : Matrix ? kMoeMatrixStage : kStagedStages]",
        ),
        (
            "moe_gguf_expert_tile<Rows, Shared, 2, true>(",
            "moe_gguf_expert_tile<Rows, Shared, 2, true, Compact>(",
        ),
        (
            "      moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation>(",
            "      moe_gguf_gate_up_tile<Rows, Tables, Shared, Activation, Compact, Indexed>(",
        ),
        (
            "  const uint steps = K / GGUF_STAGED_STEP;",
            """  if constexpr (R == 8 && is_same_v<F, FmtAF4G64>) {
    if (is_function_constant_defined(kMoeDownColumnTiles) && (kMoeDownColumnTiles & 1u) && K == 2048)
      return envdraft_gate8(x, s, scale, origin, my, simd_lane);
  }
  const uint steps = K / GGUF_STAGED_STEP;""",
        ),
    ],
)


# Produce the down projection's first eight-row tile during normalization.
file_patch(
    "runtime/metal/kernels/shared/hyper_connection.metal",
    [
        (
            "template <uint kNormHidden, bool kCombines, uint kRows, class Stream>",
            (root / "native/HyperTable.inc").read_text()
            + "\ntemplate <uint kNormHidden, bool kCombines, uint kRows, class Stream, bool kPack = false>",
        ),
        (
            "uint sg, threadgroup float *scratch, threadgroup uint *arrival) {",
            """uint sg, threadgroup float *scratch, threadgroup uint *arrival,
                                   device bfloat *table = nullptr, device float *sums = nullptr) {""",
        ),
        (
            "      out[first + i * kRowThreads] = bfloat(v);",
            """      out[first + i * kRowThreads] = bfloat(v);
      if constexpr (kPack)
        envdraft_half_table(table, sums, width, first_row + r, first + i * kRowThreads, bfloat(v));""",
        ),
        (
            "#define HYPER_NORM_STREAMS_KERNEL(",
            (root / "native/HyperNorm.inc").read_text()
            + "\n#define HYPER_NORM_STREAMS_KERNEL(",
        ),
    ],
)
file_patch(
    "runtime/ops/HyperConnection.hpp",
    [
        (
            "uint32_t groupRows = 1, bool codes = false);",
            "uint32_t groupRows = 1, bool codes = false,\n                      const LinearScratch *table = nullptr);",
        ),
    ],
)
file_patch(
    "runtime/ops/HyperConnection.cpp",
    [
        (
            "uint32_t groupRows, bool codes) {",
            "uint32_t groupRows, bool codes,\n                              const LinearScratch *table) {",
        ),
        (
            "  graph.add(kernel, std::move(bindings), hyperParams(shape, rows, injects),\n            {shape.streams,",
            """  if (table) {
    if (groupRows != 1 || shape.hidden != 2048 || rows != 8 || shape.streamElement != FloatOutput::Float32)
      throw std::invalid_argument("invalid hyper-connection normalization tile");
    requireTableScratch(*table, LinearInput::Table16, shape.width(), rows);
    bindings.insert(bindings.end(), {table->input, table->sums});
  }
  graph.add(table ? "envdraft_" + kernel : kernel, std::move(bindings), hyperParams(shape, rows, injects),
            {shape.streams,""",
        ),
    ],
)
file_patch(
    "runtime/model/Qwen4Steps.cpp",
    [
        (
            "{&Qwen4Scratch::low, bytesFor<uint16_t>(g.hyperRank), 0, false},",
            """{&Qwen4Scratch::low, bytesFor<uint16_t>(g.hyperRank),
       decode && g.hyperRank == 256 ? ops::tableSumsBytes(ops::LinearInput::Table16, g.hyperRank, 8) : 0, false},""",
        ),
    ],
)
file_patch(
    "runtime/model/QwenTarget.hpp",
    [
        (
            "struct QwenTargetDecodeBuffers final {",
            """struct QwenTargetDecodeBuffers final {
  struct BlockTrace final {
    metal::MetalBuffer scores;
    uint32_t position = 0, stride = 0, cap = 0;
  };
  BlockTrace *blockTrace = nullptr;""",
        ),
    ],
)
file_patch(
    "runtime/model/Qwen4ExpTarget.cpp",
    [
        (
            "  const ops::IndexerTreeRows tree{b.laneRows,",
            """  if (d.blockTrace && layer + 1 == geometry_.kvLayout.attentionLayers) {
    // The decode view stays live until the next step. Prefill aliases these
    // slots and is deliberately never captured.
    d.blockTrace->position = firstPositions[0];
    d.blockTrace->cap = laneCap;
    d.blockTrace->stride = h.maskWords * 32;
    if (sparse) d.blockTrace->scores = h.qsaScores;
  }
  const ops::IndexerTreeRows tree{b.laneRows,""",
        ),
        (
            '#include "model/Qwen4ExpTarget.hpp"',
            '#include "model/Qwen4ExpTarget.hpp"\n#include "model/Expert.hpp"\n#include "ops/BufferExtent.hpp"',
        ),
        (
            "  ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm,",
            """  const ops::LinearPlan downPlan = linear.plan(hyper.down, rows), upPlan = linear.plan(hyper.up, rows);
  static const auto flag = std::getenv("ENVDRAFT_HYPER");
  const bool pack = envdraft::expert.turbo && flag && flag[0] == '1' && !flag[1] &&
                    step.decode && rows == 8 && hs.hidden == 2048 && hs.streamElement == ops::FloatOutput::Float32 &&
                    operators_.hyperNormGroupRows(rows) == 1 && downPlan.input() == ops::LinearInput::Table16;
  ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm,""",
        ),
        (
            "{h.normPartials, h.normCounters}, operators_.hyperNormGroupRows(rows));",
            "{h.normPartials, h.normCounters}, operators_.hyperNormGroupRows(rows), false, pack ? &scratch : nullptr);",
        ),
        (
            "  const ops::LinearPlan downPlan = linear.plan(hyper.down, rows), upPlan = linear.plan(hyper.up, rows);\n  const bool lowInDown =",
            "  const bool lowInDown =",
        ),
        (
            "{.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,",
            """{.input = h.normalized, .output = h.low, .scratch = scratch,
                          .prepared = pack ? ops::PreparedInput{h.normalized, downPlan.input()} : ops::PreparedInput{},
                          .lowTable = lowTable},
             hyper.down,""",
        ),
        (
            "  linear.add(step.graph, {.input = h.normalized, .output = h.low,",
            """  static const auto low = std::getenv("ENVDRAFT_LOW");
  static const auto mix = std::getenv("ENVDRAFT_MIX");
  const bool join = mix && mix[0] == '1' && !mix[1];
  const bool lowTable = envdraft::expert.turbo && (join || (low && low[0] == '1' && !low[1])) &&
                        step.decode && rows == 8 && hs.hidden == 2048 && hs.rank == 256 && hs.streams == 4 &&
                        downPlan.input() == ops::LinearInput::Table16 && upPlan.input() == downPlan.input() &&
                        downPlan.configuration().splits > 1 && !hyper.down.lora && !hyper.up.lora &&
                        !hyper.down.rotation && !hyper.up.rotation && hyper.down.blocks().segments.size() == 1;
  linear.add(step.graph, {.input = h.normalized, .output = h.low,""",
        ),
        (
            "  ops::PreparedInput prepared =\n      lowInDown ? ops::PreparedInput{}",
            """  if (lowTable) {
    auto upScratch = scratch;
    upScratch.input = h.low;
    upScratch.sums = h.low.from(ops::tableBytes(hs.rank, rows));
    if (join && hyper.up.blocks().segments.size() == 1 && upPlan.configuration().splits == 1 &&
        (next == ops::LinearInput::Plain || next == ops::LinearInput::Table16)) {
      const auto &u = hyper.up.blocks().segments.front();
      if (u.formatId == quant_affine_format_of(4, 64) && !u.columnOffset && u.inputSize == 256 && u.outputSize == 8192) {
        const bool table = next == ops::LinearInput::Table16;
        if (table) ops::requireTableScratch(scratch, next, hs.hidden, rows);
        ops::requireTableScratch(upScratch, upPlan.input(), hs.rank, rows);
        ops::requireBytes(output, ops::tableBytes(hs.hidden, rows), "fused hyper mix");
        step.graph.add("envdraft_up_mix", {h.low, upScratch.sums, u.plane0, u.meta, h.normalized,
                                           output, scratch.input, scratch.sums},
                       HyperConnectionParams{rows, hs.hidden, hs.streams, hs.rank, uint32_t(table)},
                       {64, 1, 1}, {128, 1, 1});
        step.graph.specialize({{5, 1u}});
        return table ? ops::PreparedInput{output, next} : ops::PreparedInput{};
      }
    }
    linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = upScratch,
                            .prepared = {h.low, upPlan.input()}}, hyper.up, upPlan);
    return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, rows, scratch, next);
  }
  ops::PreparedInput prepared =
      lowInDown ? ops::PreparedInput{}""",
        ),
    ],
)


# Apple9 can serve more than eight routes per expert on its staged M32
# kernel. Set the tile in the planner so scratch and indirect grids agree.
file_patch(
    "runtime/ops/KernelSelection.cpp",
    [
        ("#include <array>", "#include <array>\n#include <cstdlib>"),
        (
            "  config.expertTile = routes <= shape.experts ? MoeExpertTile::M8 : MoeExpertTile::M32;",
            """  config.expertTile = routes <= shape.experts ? MoeExpertTile::M8 : MoeExpertTile::M32;
  static const auto reuse = std::getenv("ENVDRAFT_REUSE16");
  static const auto exact = std::getenv("ENVDRAFT_TILE16");
  const bool tile16 = exact && exact[0] == '1' && !exact[1];
  if (step == StepKind::Decode && rows == 16 && (tile16 || (reuse && reuse[0] == '1' && !reuse[1])) &&
      calibration.matmulLanes == MatmulLanes::Pairs && !shape.trellisExperts &&
      shape.sharedSlices == 1 && shape.hiddenSize == 2048 &&
      shape.expertIntermediateSize == 512 && shape.expertsPerToken == 8)
    config.expertTile = tile16 ? MoeExpertTile::M16 : MoeExpertTile::M32;""",
        ),
    ],
)

# Only change the census grouping. Captured commands stay untouched.
file_patch(
    "dev/benchmarks/decode_profile.mm",
    [
        (
            '#include "benchmarks/ExpertRouting.hpp"',
            '#include "benchmarks/ExpertRouting.hpp"\n#include <cstdlib>\n#include <cstring>',
        ),
        (
            "    for (const metal::ComputeDispatch &dispatch : all) byPipeline[dispatch.pipelineName].push_back(dispatch);",
            """    const auto flag = std::getenv("ENVDRAFT_SHAPES");
    for (const metal::ComputeDispatch &dispatch : all) {
      std::string name = dispatch.pipelineName;
      if (flag && flag[0] == '1' && !flag[1] && name.starts_with("gguf_decode_sg_") &&
          dispatch.bytes.size() && dispatch.bytes.begin()->sizeBytes >= 3 * sizeof(uint32_t)) {
        // Both GgufDecodeParams variants begin with input_size, splits, out_stride.
        uint32_t shape[3];
        std::memcpy(shape, dispatch.bytes.begin()->data, sizeof(shape));
        name += "_k" + std::to_string(shape[0]) + "_n" + std::to_string(shape[2]) +
                "_s" + std::to_string(shape[1]) + "_x" + std::to_string(dispatch.threadgroups.x);
      }
      byPipeline[name].push_back(dispatch);
    }""",
        ),
    ],
)

# ENVDRAFT_THREADS uses the sizes from Gguf.h. ENVDRAFT_SYNC compares
# serial encoding to explicit inter-dispatch barriers on long command lists.
file_patch(
    "runtime/metal/MetalBackend.mm",
    [
        (
            "#include <unistd.h>",
            "#include <unistd.h>\n\n" + (root / "native/StageTiming.inc").read_text(),
        ),
        (
            "[[maybe_unused]] bool stagedExpertTiles) {",
            "[[maybe_unused]] bool stagedExpertTiles, uint32_t *readMask = nullptr) {",
        ),
        (
            "        uint32_t bufferIndices = 0;",
            "        uint32_t bufferIndices = 0;\n        uint32_t readMask = 0;",
        ),
        (
            "    std::unordered_map<PipelineKey, id<MTLComputePipelineState>,",
            """    struct PipelineInfo {
        __strong id<MTLComputePipelineState> state;
        uint32_t readMask;
    };
    std::unordered_map<PipelineKey, PipelineInfo,""",
        ),
        (
            "cached != pipelines.end())\n                item.pipeline = cached->second;",
            """cached != pipelines.end()) {
                item.pipeline = cached->second.state;
                item.readMask = cached->second.readMask;
            }""",
        ),
        (
            """                if (!item.pipeline)
                    item.pipeline =
                        pipelines.find(PipelineKeyView{item.source->pipelineName, item.source->constants})->second;""",
            """                if (!item.pipeline) {
                    const auto &cached =
                        pipelines.find(PipelineKeyView{item.source->pipelineName, item.source->constants})->second;
                    item.pipeline = cached.state;
                    item.readMask = cached.readMask;
                }""",
        ),
        (
            "        struct Creation {",
            "        struct Creation {\n            uint32_t readMask = 0;",
        ),
        (
            "requested[index].constants, staged);",
            "requested[index].constants, staged, &created[index].readMask);",
        ),
        (
            "                              creations[index].pipeline);",
            "                              PipelineInfo{creations[index].pipeline, creations[index].readMask});",
        ),
        (
            "                    auto step = events.begin();",
            """                    static const auto sync = std::getenv("ENVDRAFT_SYNC");
                    static const auto independent = std::getenv("ENVDRAFT_INDEPENDENT");
                    const bool waves = independent && (independent[0] >= '1' && independent[0] <= '6') && !independent[1] &&
                        events.empty() && dispatches.size() >= 256 &&
                        std::ranges::any_of(dispatches, [](const auto &d) {
                            return d.source->pipelineName == "decode_accept_tree";
                        });
                    const bool explicitSync = waves || (sync && sync[0] == '1' && !sync[1] &&
                                              dispatches.size() >= 256);
                    envdraft::Independent pending;
                    const bool plain = waves && independent[0] >= '4';
                    const bool bounded = waves && independent[0] >= '5';
                    const bool scoped = waves && independent[0] == '6';
                    const auto mustFence = [&](envdraft::Independent &state, const PreparedDispatch &op) {
                        const auto &d = *op.source;
                        const bool direct = !d.indirectThreadgroups.buffer && (!d.addresses.buffers || bounded);
                        const size_t listed = d.addresses.buffers ? d.addresses.buffers->size() : 0;
                        return state.fence(direct ? d.buffers.size()+listed : 0, [&](size_t i) -> envdraft::Independent::View {
                            const bool table = i >= d.buffers.size();
                            const auto &v = table ? *(*d.addresses.buffers)[i-d.buffers.size()].impl_ :
                                                   *d.buffers[i].buffer.impl_;
                            // Explicit addresses are tracked as writes. Reject
                            // any nested address reachable within these bytes.
                            const auto &ranges = v.allocation->reaches;
                            if (v.allocation->owner || (!ranges.empty() && (!bounded ||
                                envdraft::Independent::reachesTable(ranges,v.offsetBytes,v.lengthBytes))) ||
                                (!plain && v.allocation->reach != BufferReach::Bound)) return {};
                            if (table) return {v.allocation.get(), v.offsetBytes, v.lengthBytes, false};
                            const auto slot = d.buffers[i].index;
                            const bool read = slot < 32 && (op.readMask & (1u << slot));
                            return {v.allocation.get(), v.offsetBytes, v.lengthBytes, read};
                        });
                    };
                    std::vector<size_t> order;
                    if (waves && independent[0] >= '3') {
                        size_t unknown = 0, pairs = 0, conflict = 0;
                        order = envdraft::Independent::qkvOrder(dispatches.size(),
                            [&](size_t i) -> std::string_view { return dispatches[i].source->pipelineName; },
                            [&](size_t a, size_t b) {
                                envdraft::Independent test;
                                ++pairs;
                                    if (std::getenv("ENVDRAFT_BINDING_STATS")) {
                                        static thread_local unsigned emitted = 0;
                                        if (emitted++ < 12) for (auto idx : {a, b}) {
                                            const auto &op = dispatches[idx];
                                            const auto &d = *op.source;
                                            std::fprintf(stderr, "envdraft bindings %s indirect %d table %zu",
                                                d.pipelineName.c_str(), int(bool(d.indirectThreadgroups.buffer)),
                                                d.addresses.buffers ? d.addresses.buffers->size() : size_t(0));
                                            for (const auto &binding : d.buffers) {
                                                const auto &v = *binding.buffer.impl_;
                                                const auto slot = binding.index;
                                                const bool read = slot < 32 && (op.readMask & (1u << slot));
                                                std::fprintf(stderr, " %u:%c%c%c", unsigned(slot), read?'r':'w',
                                                    v.allocation->owner?'e':'i', v.allocation->reaches.empty()?'-':'t');
                                            }
                                            std::fprintf(stderr, "\\n");
                                        }
                                    }
                                if (mustFence(test, dispatches[a])) { ++unknown; return false; }
                                if (!mustFence(test, dispatches[b])) return true;
                                if (test.unknown) ++unknown;
                                else ++conflict;
                                return false;
                            });
                        if (std::getenv("ENVDRAFT_WAVE_STATS")) {
                            size_t advanced = 0;
                            for (size_t i = 0; i < order.size(); ++i) advanced += order[i] > i;
                            std::fprintf(stderr, "envdraft qkv earlier %zu of %zu pairs %zu unknown %zu conflicts %zu\\n",
                                         advanced, dispatches.size(), pairs, unknown, conflict);
                        }
                    }
#ifdef SPLASH_BACKEND_INSTRUMENTATION
                    envdraft::StageTiming clock(command, dispatches, !explicitSync && events.empty());
#endif
                    size_t concurrent = 0;
                    id<MTLFence> regionFence = nil;
                    auto step = events.begin();""",
        ),
        (
            "const PreparedDispatch &item = dispatches[index];",
            "const PreparedDispatch &item = dispatches[order.empty() ? index : order[index]];",
        ),
        (
            "                        const ComputeDispatch &dispatch = *item.source;\n                        if (!encoder) {",
            (
                "                        const ComputeDispatch &dispatch = *item.source;\n"
                "#ifdef SPLASH_BACKEND_INSTRUMENTATION\n"
                "                        if (encoder && clock.boundary(index)) {\n"
                "                            [encoder endEncoding];\n"
                "                            encoder = nil;\n"
                "                        }\n"
                "#endif\n"
                """                        // qkvOrder moves only QKV, placing it directly after
                        // an index operation that passed the same hazard test.
                        const bool second = scoped && order[index] > index;
                        const bool first = scoped && index+1 < order.size() && order[index+1] > index+1;
                        const bool cut = scoped && encoder && (first || (index && order[index-1] > index-1));
                        if (cut) {
                            if (!regionFence) regionFence = [command.device newFence];
                            if (!regionFence) failEncoding("unable to create Metal region fence");
                            [encoder updateFence:regionFence];
                            [encoder endEncoding];
                            encoder = nil;
                        }
                        const bool continuing = encoder != nil;
                        if (!encoder) {"""
            ),
        ),
        (
            "                            encoder = [command computeCommandEncoder];",
            """#ifdef SPLASH_BACKEND_INSTRUMENTATION
                            if (clock.samples) encoder = clock.open(command);
                            else
#endif
                            encoder = (scoped ? first : explicitSync)
                                ? [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                : [command computeCommandEncoder];""",
        ),
        (
            """                            encoderResidency.begin(encoder);
                        }
                        [encoder setComputePipelineState:item.pipeline];""",
            """                            if (cut) [encoder waitForFence:regionFence];
                            encoderResidency.begin(encoder);
                        }
                        if (scoped) {
                            concurrent += second;
                        } else if (explicitSync) {
                            bool barrier = true;
                            if (waves) {
                                barrier = mustFence(pending,item);
                                concurrent += index && !barrier;
                            }
                            if (continuing && barrier)
                                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [encoder setComputePipelineState:item.pipeline];""",
        ),
        (
            "                    encodeSteps(dispatches.size());",
            r"""                    if (waves && std::getenv("ENVDRAFT_WAVE_STATS"))
                        std::fprintf(stderr, "envdraft independent %zu of %zu\n", concurrent, dispatches.size());
                    encodeSteps(dispatches.size());""",
        ),
        (
            "#include <cstring>",
            '#include <cstring>\n#include <cstdlib>\n#include <cstdio>\n#include "model/Independent.hpp"\n#include "metal/abi/Gguf.h"',
        ),
        (
            """    id<MTLComputePipelineState> result =
        [device newComputePipelineStateWithFunction:function error:&error];""",
            """    const bool dense = name.starts_with("gguf_decode_sg_") &&
        (name.ends_with("_l1") || name.ends_with("_l2"));
    const bool expert = name == "moe_expert_gguf_m8_chained";
    static const auto widths = std::getenv("ENVDRAFT_THREADS");
    static const auto waveMode = std::getenv("ENVDRAFT_INDEPENDENT");
    id<MTLComputePipelineState> result = nil;
    if ((dense || expert) && widths && widths[0] == '1' && !widths[1]) {
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = function;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        desc.maxTotalThreadsPerThreadgroup = dense ? GGUF_REGISTER_THREADS : GGUF_STAGED_THREADS;
        result = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                  reflection:nil error:&error];
    } else if (readMask && waveMode && waveMode[0] >= '2' && waveMode[0] <= '6' && !waveMode[1]) {
        MTLComputePipelineReflection *info = nil;
        result = [device newComputePipelineStateWithFunction:function options:MTLPipelineOptionBindingInfo
                                                  reflection:&info error:&error];
        uint32_t readers = 0, others = 0;
        for (id<MTLBinding> slot in info.bindings) {
            if (slot.type != MTLBindingTypeBuffer || slot.index >= 32) continue;
            if (slot.access == MTLBindingAccessReadOnly)
                readers |= 1u << slot.index;
            else
                others |= 1u << slot.index;
        }
        *readMask = readers & ~others;
    } else {
        result = [device newComputePipelineStateWithFunction:function error:&error];
    }""",
        ),
    ],
)

# Deliberately extrapolate the causal 8-row draft with eight additional
# masks. Do not edit its checkpoint or touch the target's verify width.
file_patch(
    "runtime/model/ModelDescriptor.mm",
    [
        (
            '#include "ModelDescriptor.hpp"',
            '#include "ModelDescriptor.hpp"\n#include <cstdlib>',
        ),
        (
            "  if (trainedRows >= SPLASH_DRAFT_LONG_QUERY_ROWS) heads.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS;",
            """  const auto extend = std::getenv("ENVDRAFT_LONG");
  if (trainedRows >= SPLASH_DRAFT_LONG_QUERY_ROWS ||
      (extend && extend[0] == '1' && !extend[1] && trainedRows == 8 &&
       target.hyperConnected() && target.maskToken == 248077 && target.draftReadsNextMix))
    heads.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS;""",
        ),
    ],
)
file_patch(
    "runtime/ops/ExecutionPlans.hpp",
    [
        ("#include <cstdint>", "#include <cstdint>\n#include <cstdlib>"),
        (
            "    return lanes == 1 && calibration().matmulLanes == MatmulLanes::Quads ? longest : SPLASH_DRAFT_QUERY_ROWS;",
            """    static const auto extend = std::getenv("ENVDRAFT_LONG");
    const bool experiment = extend && extend[0] == '1' && !extend[1];
    return lanes == 1 && (experiment || calibration().matmulLanes == MatmulLanes::Quads)
               ? longest : SPLASH_DRAFT_QUERY_ROWS;""",
        ),
    ],
)

# Pair adjacent lanes with one 128-bit state access each, keeping sgmatrix
# fragment layout and every FP32 recurrence exactly as in the original scan.
file_patch(
    "runtime/ops/GDN.cpp",
    [
        ("#include <cstddef>", "#include <cstddef>\n#include <cstdlib>"),
        (
            "  graph.addresses(buffers.states, true);",
            """  static const auto pair = std::getenv("ENVDRAFT_GDN_PAIR");
  // Apple9 calibrates this path at 8 simdgroups. Keep the other
  // geometry unchanged for the upstream bitwise equivalence test.
  const bool paired = pair && pair[0] == '1' && !pair[1] && simdgroups == 8 && shape.headDimension == 128 &&
      state.format == GdnStateFormat::Float32 &&
      ((state.convolutionStateBytes | state.recurrentLayerBytes) & 15) == 0;
  graph.specialize({{7, paired ? 1u : 0u}});
  graph.addresses(buffers.states, true);""",
        ),
    ],
)
file_patch(
    "runtime/metal/kernels/common/gdn_decode.h",
    [
        (
            '#include "metal/kernels/common/state_codec.h"',
            """#include "metal/kernels/common/state_codec.h"
constant uint kEnvGdnPath [[function_constant(7)]];
constant bool kEnvGdnPair = is_function_constant_defined(kEnvGdnPath) && kEnvGdnPath == 1u;""",
        ),
        (
            """    for (uint step = 0; step < Steps; ++step)
      state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + first(batch) + 8 * step));""",
            """    // Lane 2j reads both fragments of the even step, 2j+1 those of
    // the odd step. Exchange only the off-diagonal fragments.
    const bool odd = (lane & 1u) != 0;
    const uint base = first(batch) + (odd ? 6u : 0u);
    if (kEnvGdnPair) {
      for (uint step = 0; step < Steps; step += 2) {
        const float4 v = *reinterpret_cast<device const packed_float4 *>(state_in + base + 8 * step);
        const float2 peer = simd_shuffle_xor(odd ? v.xy : v.zw, 1);
        state[step] = odd ? peer : v.xy;
        state[step + 1] = odd ? v.zw : peer;
      }
    } else {
      for (uint step = 0; step < Steps; ++step)
        state[step] = float2(*reinterpret_cast<device const vec<State, 2> *>(state_in + first(batch) + 8 * step));
    }""",
        ),
        (
            """    for (uint step = 0; step < Steps; ++step)
      *reinterpret_cast<device vec<State, 2> *>(state_out + first(batch) + 8 * step) = vec<State, 2>(state[step]);""",
            """    if (kEnvGdnPair) {
      for (uint step = 0; step < Steps; step += 2) {
        const float2 evenStep = state[step], oddStep = state[step + 1];
        const float2 peer = simd_shuffle_xor(odd ? evenStep : oddStep, 1);
        const float4 v = odd ? float4(peer, oddStep) : float4(evenStep, peer);
        *reinterpret_cast<device packed_float4 *>(state_out + base + 8 * step) = packed_float4(v);
      }
    } else {
      for (uint step = 0; step < Steps; ++step)
        *reinterpret_cast<device vec<State, 2> *>(state_out + first(batch) + 8 * step) = vec<State, 2>(state[step]);
    }""",
        ),
    ],
)

file_patch(
    "runtime/ops/ExecutionPlans.cpp",
    [
        ("#include <array>", "#include <array>\n#include <cstdlib>"),
        (
            "  return GDN::decodeSimdgroups(shape, lanes, calibration().cores, calibration().gdn.ownCoreSimdgroups);",
            """  static const auto wide = std::getenv("ENVDRAFT_GDN16");
  if (wide && wide[0] == '1' && !wide[1] && lanes == 1 && calibration().cores == 40 &&
      shape.valueHeads == 32 && shape.headDimension == 128)
    return 16;
  return GDN::decodeSimdgroups(shape, lanes, calibration().cores, calibration().gdn.ownCoreSimdgroups);""",
        ),
    ],
)
