import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import whisper_loop_cleaner as w  # noqa: E402


def seg(t, start, text):
    return {"start": float(start), "end": float(start) + 2.0, "text": text}


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = w.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Collapse(unittest.TestCase):
    def texts(self, segs):
        return [s["text"] for s in segs]

    def test_single_line_loop(self):
        segs = [seg(0, 0, "Hello."), *[seg(0, i * 2, " By leveraging tools.") for i in range(1, 50)], seg(0, 200, "Bye.")]
        kept, dropped = w.collapse(segs)
        self.assertEqual(self.texts(kept), ["Hello.", " By leveraging tools.", "Bye."])
        self.assertEqual(len(dropped), 48)

    def test_two_repeats_are_kept(self):
        segs = [seg(0, 0, "No."), seg(0, 2, "No."), seg(0, 4, "Fine.")]
        kept, dropped = w.collapse(segs)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, [])

    def test_two_line_cycle(self):
        segs = [seg(0, i, t) for i, t in enumerate(["A one.", "B two."] * 5)]
        kept, _ = w.collapse(segs)
        self.assertEqual(self.texts(kept), ["A one.", "B two."])

    def test_blanks_between_repeats(self):
        segs = []
        for i in range(6):
            segs += [seg(0, i * 4, "Same thing."), seg(0, i * 4 + 2, "  ")]
        kept, dropped = w.collapse(segs)
        self.assertEqual(self.texts(kept), ["Same thing."])
        self.assertEqual(len(dropped), 11)

    def test_case_and_punctuation_ignored(self):
        segs = [seg(0, 0, "Thank you."), seg(0, 2, "thank you"), seg(0, 4, "THANK YOU!")]
        kept, _ = w.collapse(segs)
        self.assertEqual(len(kept), 1)

    def test_clean_input_untouched(self):
        segs = [seg(0, i, "Line %d." % i) for i in range(20)]
        kept, dropped = w.collapse(segs)
        self.assertEqual(kept, segs)
        self.assertEqual(dropped, [])

    def test_min_repeats_validated(self):
        with self.assertRaises(ValueError):
            w.collapse([], min_repeats=1)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def make_json(self, n_loop=30):
        segs = [seg(0, 0, " Intro."), *[seg(0, 2 + i * 2, " Stuck here.") for i in range(n_loop)], seg(0, 400, " End.")]
        data = {"text": "".join(s["text"] for s in segs), "segments": segs, "language": "en"}
        p = os.path.join(self.d, "talk.json")
        with open(p, "w") as f:
            json.dump(data, f)
        for fmt in ("srt", "vtt", "txt", "tsv"):
            with open(os.path.join(self.d, "talk." + fmt), "w") as f:
                f.write(w.render(fmt, segs))
        return p

    def test_json_rewrites_siblings(self):
        p = self.make_json()
        code, out, err = run_cli(self.d)
        self.assertEqual(code, 0)
        with open(p) as f:
            data = json.load(f)
        self.assertEqual([s["text"] for s in data["segments"]], [" Intro.", " Stuck here.", " End."])
        self.assertEqual(data["text"], " Intro. Stuck here. End.")
        with open(os.path.join(self.d, "talk.txt")) as f:
            self.assertEqual(f.read(), "Intro.\nStuck here.\nEnd.\n")
        with open(os.path.join(self.d, "talk.srt")) as f:
            self.assertEqual(f.read().count("-->"), 3)
        self.assertTrue(os.path.exists(p + ".orig"))
        self.assertIn("WARNING", err)  # 29 x 2s of a 402s file is > 10%

    def test_dry_run_and_check_write_nothing(self):
        p = self.make_json()
        before = read(p)
        self.assertEqual(run_cli("--dry-run", p)[0], 0)
        self.assertEqual(run_cli("--check", p)[0], 1)
        self.assertEqual(read(p), before)
        self.assertFalse(os.path.exists(p + ".orig"))

    def test_srt_only(self):
        segs = [seg(0, 0, "Hi."), *[seg(0, 2 + i * 2, "Again.") for i in range(5)]]
        p = os.path.join(self.d, "only.srt")
        with open(p, "w") as f:
            f.write(w.render("srt", segs))
        code, _, _ = run_cli("--no-backup", p)
        self.assertEqual(code, 0)
        self.assertEqual([s["text"] for s in w.parse_cues(read(p))], ["Hi.", "Again."])
        self.assertFalse(os.path.exists(p + ".orig"))

    def test_vtt_with_header_and_settings(self):
        vtt = ("WEBVTT\n\nNOTE made by a tool\n\n"
               "00:01.000 --> 00:02.500 align:start\nOne.\n\n"
               "00:02.500 --> 00:04.000\nOne.\n\n00:04.000 --> 00:05.000\nOne.\n\n"
               "01:00:05.000 --> 01:00:06.000\nTwo.\n")
        segs = w.parse_cues(vtt)
        self.assertEqual([s["text"] for s in segs], ["One.", "One.", "One.", "Two."])
        self.assertAlmostEqual(segs[3]["start"], 3605.0)
        kept, _ = w.collapse(segs)
        self.assertEqual(len(kept), 2)

    def test_folder_prefers_json_over_srt(self):
        self.make_json()
        files = w.collect([self.d])
        self.assertEqual([os.path.basename(f) for f in files], ["talk.json"])

    def test_non_whisper_json_is_an_error(self):
        p = os.path.join(self.d, "x.json")
        with open(p, "w") as f:
            json.dump({"hello": 1}, f)
        code, _, err = run_cli(p)
        self.assertEqual(code, 2)
        self.assertIn("segments", err)

    def test_clean_file_reports_no_loops(self):
        p = os.path.join(self.d, "ok.srt")
        with open(p, "w") as f:
            f.write(w.render("srt", [seg(0, i, "Line %d." % i) for i in range(5)]))
        code, out, _ = run_cli(p)
        self.assertEqual(code, 0)
        self.assertIn("no loops", out)


if __name__ == "__main__":
    unittest.main()
