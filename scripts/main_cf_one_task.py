import logging
import os
import sys

import tyro

sys.path.insert(0, os.path.join(os.environ["CF"], "eval"))
import main_cf

task_id = int(sys.argv.pop(1))
sys.argv += ["--args.starting_task_id", str(task_id)]

original_make_benchmark = main_cf.benchmark.Benchmark._make_benchmark


def make_benchmark_ending_after_our_task(self):
    original_make_benchmark(self)
    self.n_tasks = task_id + 1


main_cf.benchmark.Benchmark._make_benchmark = make_benchmark_ending_after_our_task

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(main_cf.eval_libero)
