// Permutation of 16 producer groups and 32 consumer groups per live tile.
// Start 'lead' complete producers before interleaving later producers with
// the earliest consumers. Keep the original ready words and fallback path.
inline uint envdraft_overlap(uint i, uint live, uint lead) {
  if (live <= lead || i < lead * 16u)
    return i;
  const uint offset = i - lead * 16u;
  const uint tile = offset / 48u;
  if (tile >= live - lead)
    return i; // final 'lead' consumers already have their original indices
  const uint col = offset - tile * 48u;
  if (col < 16u)
    return (lead + tile) * 16u + col;
  return live * 16u + tile * 32u + col - 16u;
}
