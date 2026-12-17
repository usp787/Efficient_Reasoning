"""Offline CPU checks for prune_pilot.py with a tiny random Qwen2 model: shards, resume rules, snapshots."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

import prune_greedy as pg
import prune_pilot as pp
from bench_prune import read, save
from test_prune_greedy import example, tiny_model


def decode(ids):
    return " ".join(map(str, ids))


def truncated(rec, k):
    part = copy.deepcopy(rec)
    for key in ("path", "margin", "top", "seconds", "logical_tokens"):
        part[key] = part[key][:k]
    part["done"] = False
    return part


class ShardTests(unittest.TestCase):
    def test_snake_balances_count_and_cost(self):
        rng = random.Random(0)
        exs = [dict(idx=i, predicted_s=rng.randint(130, 499) ** 2.69) for i in range(256)]
        out = pp.snake_shards([dict(e) for e in exs])
        self.assertEqual([e["shard"] for e in out[:8]], [0, 1, 1, 0, 0, 1, 1, 0])
        self.assertEqual(sum(e["shard"] == 0 for e in out), 128)
        cost = [sum(e["predicted_s"] for e in out if e["shard"] == k) for k in (0, 1)]
        self.assertLess(abs(cost[0] - cost[1]) / sum(cost), 0.01)
        self.assertEqual(out, pp.snake_shards([dict(e) for e in reversed(exs)]))
        self.assertEqual([e["predicted_s"] for e in out], sorted((e["predicted_s"] for e in exs), reverse=True))


class PruneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        cases = [example("a", 5, 12, 3, 1), example("b", 3, 30, 4, 2), example("c", 9, 20, 1, 3),
                 example("d", 4, 9, 2, 5)]
        cls.states = [dict(ex, idx=i, n=len(ex["reason"]), predicted_s=float(len(ex["reason"])), shard=k)
                      for i, (ex, k) in enumerate(zip(cases, [0, 1, 0, 1]))]
        cls.whole = {}
        for s in cls.states:
            rec = pg.new_record(s, None, n_del=s["n"] - 1)
            assert pg.run(cls.model, s, rec)
            cls.whole[s["key"]] = rec

    def shard(self, run, shard, name, may_resume=True, stop=float("inf")):
        job = run / "jobs" / name
        job.mkdir(parents=True)
        return pp.prune_examples(self.model, self.states, run, job, shard, may_resume=may_resume, stop=stop)

    def assertWhole(self, run, key):
        rec = read(run / "paths" / f"{key}.json")
        self.assertTrue(rec["done"])
        self.assertEqual(rec["n_del"], rec["n"] - 1)
        self.assertEqual(rec["path"], self.whole[key]["path"])
        self.assertEqual(rec["top"], self.whole[key]["top"])
        return rec

    def test_shards_run_in_order_to_one_kept_token(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            log = self.shard(run, 0, "j1")
            self.assertEqual(log["finished"], ["a", "c"])
            self.assertFalse((run / "paths" / "b.json").exists())
            self.assertEqual(log["shards_finished"], {0: 2, 1: 0})
            log = self.shard(run, 1, "j2")
            self.assertEqual(log["finished"], ["b", "d"])
            self.assertEqual(log["shards_finished"], {0: 2, 1: 2})
            for key in "abcd":
                rec = self.assertWhole(run, key)
                self.assertEqual(len(rec["segments"]), 1)

    def test_verified_resume_continues_exactly(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "paths").mkdir()
            save(run / "paths" / "b.json", truncated(self.whole["b"], 11))
            log = self.shard(run, 1, "j1")
            self.assertEqual(log["resumed"], [dict(key="b", from_step=11)])
            self.assertEqual(log["restarted"], [])
            rec = self.assertWhole(run, "b")
            self.assertEqual([s["start_step"] for s in rec["segments"]], [11])

    def test_mismatched_or_unverified_partial_starts_over(self):
        for may_resume, tamper in ((True, True), (False, False)):
            with self.subTest(may_resume=may_resume, tamper=tamper), tempfile.TemporaryDirectory() as td:
                run = Path(td)
                (run / "paths").mkdir()
                part = truncated(self.whole["b"], 11)
                if tamper:
                    part["top"][-1][0][1] += 1e-9
                save(run / "paths" / "b.json", part)
                log = self.shard(run, 1, "j1", may_resume=may_resume)
                self.assertEqual(log["restarted"], [dict(key="b", had_steps=11, may_resume=may_resume)])
                self.assertEqual(read(run / "paths" / "b.set-aside-j1.json")["path"], part["path"])
                rec = self.assertWhole(run, "b")
                self.assertEqual([s["start_step"] for s in rec["segments"]], [0])

    def test_later_shard_finishes_earlier_leftovers(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "paths").mkdir()
            save(run / "paths" / "a.json", truncated(self.whole["a"], 5))
            log = self.shard(run, 1, "j1")
            self.assertEqual(log["finished"], ["b", "d", "a", "c"])
            self.assertEqual(log["resumed"], [dict(key="a", from_step=5)])
            for key in "abcd":
                self.assertWhole(run, key)

    def test_deadline_stops_and_next_job_continues(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            log = self.shard(run, 0, "j1", stop=0)
            self.assertEqual((log["finished"], log["stopped_at"]), ([], "a"))
            self.assertEqual(read(run / "paths" / "a.json")["path"], [])
            log = self.shard(run, 0, "j2")
            self.assertEqual((log["finished"], log["resumed"], log["restarted"]), (["a", "c"], [], []))
            self.assertEqual([s["job"] for s in self.assertWhole(run, "a")["segments"]], ["j1", "j2"])

    def test_check_replay_detects_a_changed_log(self):
        rec = self.whole["b"]
        windows = pp.check_replay(self.model, self.states[1], rec)
        self.assertEqual(list(windows), ["0", str(len(rec["path"]) // 2), str(len(rec["path"]) - 3)])
        self.assertTrue(all(v == [True, True, True] for v in windows.values()))
        bad = copy.deepcopy(rec)
        bad["top"][len(rec["path"]) // 2][1][1] -= 1e-9
        self.assertEqual(pp.check_replay(self.model, self.states[1], bad)[str(len(rec["path"]) // 2)],
                         [False, True, True])

    def test_snapshots_follow_the_deletion_order(self):
        pool = {s["idx"]: dict(question="q", gold="1", response_reason=decode(s["reason"]), response_answer="{}")
                for s in self.states}
        recs = dict(self.whole, c=truncated(self.whole["c"], 4))
        lines, rows, partial = pp.export_rows(self.states, recs, pool, decode)
        self.assertEqual(partial, [dict(key="c", shard=0, steps=4, n_del=19)])
        self.assertEqual([json.loads(x)["key"] for x in lines], ["a", "b", "d"])
        by_key = {s["key"]: s for s in self.states}
        for x in map(json.loads, lines):
            n, order, ex = x["n"], x["deletion_order"], by_key[x["key"]]
            self.assertEqual(sorted(order), list(range(n)))
            self.assertEqual(order[:-1], self.whole[x["key"]]["path"])
            self.assertEqual([lv["n_kept"] for lv in x["levels"]], [int(n * k) for k in pp.LEVELS])
            for lv in x["levels"]:
                kept = sorted(order[n - lv["n_kept"]:]) if lv["n_kept"] else []
                self.assertEqual(lv["reasoning"], decode([ex["reason"][i] for i in kept]))
            secs = [lv["seconds"] for lv in x["levels"]]
            self.assertEqual(secs, sorted(secs))
        self.assertEqual(json.loads(lines[2])["levels"][-1], dict(  # n = 9: the 10% level keeps nothing
            keep_ratio=0.1, n_kept=0, seconds=sum(self.whole["d"]["seconds"]), reasoning="", new_replacement_chars=0))
        summary = pp.summarize(rows, partial, self.states)
        self.assertEqual((summary["finished"], summary["missing"], summary["decode_mismatches"]), (3, ["c"], []))
        self.assertEqual(summary["finished_by_shard"], {0: 1, 1: 2})
        self.assertIsNone(summary["actual_over_predicted_to10_beyond_calibration"])


if __name__ == "__main__":
    unittest.main()
