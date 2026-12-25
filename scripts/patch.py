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
  const bool wideCopy = !impl_->forcedStep && !impl_->verifyBudget && !constrained && width==1 &&
      impl_->mostStepRows >= kDecodeRows && holds[0] >= kDecodeRows && requests[0]->router.wide;
  const ops::StepRows step = singleRow ? StepCosts::forced(width,width,std::nullopt) :
      wideCopy ? StepCosts::forced(width,kDecodeRows,std::nullopt) : choice.step;""",
)
sub(
    "  for (Impl::DecodeLaneResult &lane : lanes)\n    lane.drafted = drafted;",
    """  if (singleRow) drafted = ahead = false;
  for (Impl::DecodeLaneResult &lane : lanes)
    lane.drafted = drafted;""",
)
sub(
    "      entry.generatedTokens += laneResult.retained;",
    """      entry.router.observe(entry.lookupChain, {targetTokens, laneResult.retained-1},laneResult.rows.rows);
      entry.generatedTokens += laneResult.retained;""",
)
# Permit upgrading the exact runtime adapter from commit 106a601.
v1 = "c6d82c6f8af7757e9d9417782e3cd2967e615f52af00e2083efd9aa917ccf411"
if (
    p.read_text() not in (before, t)
    and hashlib.sha256(p.read_bytes()).hexdigest() != v1
):
    sys.exit("Refusing to overwrite local Runtime.cpp changes")
p.write_text(t)
for name in ("EnvDraft.hpp", "Policy.inc", "Width.hpp", "Width.inc"):
    shutil.copyfile(root / "native" / name, p.parent / name)
