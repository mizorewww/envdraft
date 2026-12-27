import unittest
from types import SimpleNamespace

from bench.alpha_copy import LEX, Stream, Wire, best_ms, kind, matched, proposals, remap


class Bytes:
    def get_added_tokens_decoder(self):
        return {}

    def id_to_token(self, k):
        if k == 32:
            return "Ġ"
        return chr(k)

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode()))


class TestAlpha(unittest.TestCase):
    def test_substitution_is_causal_and_does_not_reparse_old_text(self):
        text = b"source.ready() && source.write()\ndst.ready() && "
        s = Stream()
        for b in text:
            s.push(bytes([b]))
        whole = Stream()
        whole.push(text)
        choice = s.propose()
        self.assertEqual(choice, whole.propose())
        self.assertEqual(choice, s.propose())
        self.assertTrue(choice[1].startswith(b"source.write()"))
        self.assertTrue(choice[2].startswith(b"dst.write()"))
        s.push(b"dst.more()")
        self.assertEqual(s.words + [s.pending], LEX.findall(text + b"dst.more()"))
        with self.assertRaises(ValueError):
            Stream(0)

    def test_unfinished_identifier_does_not_see_future_suffix(self):
        wire = Wire(Bytes())
        history = list(b"a[i] = a[j]; ")
        prefix = list(b"longer[i] = ")
        a = list(proposals(wire, history, prefix + list(b"other")))
        b = list(proposals(wire, history, prefix + list(b"longer")))
        self.assertEqual(a[: len(prefix)], b[: len(prefix)])
        self.assertEqual(bytes(a[len(prefix) - 1][2][:6]), b"longer")
        wire.tk.encode = lambda *a, **k: SimpleNamespace(ids=[1234, 0])
        self.assertEqual(wire.tokens([97], b"b"), [])

    def test_one_to_one(self):
        for s in (b"a+a b+c", b"a+b c+c", b"a+b c+1", b"for+b c+d"):
            w = LEX.findall(s)
            n, _ = remap(w, list(map(kind, w)), 3, 7)
            self.assertLess(n, 3)
        self.assertEqual(matched([9, 8, 7, 6], 0, [8, 7, 5]), 3)
        self.assertEqual(matched([9, 8, 248044, 6], 0, [8, 248044, 6]), 3)

    def test_hindsight_can_choose_short_prefix(self):
        self.assertAlmostEqual(best_ms([1] * 9, [9] + [1] * 8), 27.76)
        self.assertAlmostEqual(best_ms([1, 1, 8] + [1] * 7, [8] + [1] * 9), 38.8)
        with self.assertRaises(ValueError):
            best_ms([1, 1], [1, 2])
