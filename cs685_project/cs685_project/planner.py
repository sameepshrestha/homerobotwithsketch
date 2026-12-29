import os
import tempfile

from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, get_environment

get_environment().credits_stream = None


def plan(domain_file, problem_text):
    with tempfile.NamedTemporaryFile('w', suffix='.pddl', delete=False) as f:
        f.write(problem_text)
        problem_file = f.name
    try:
        problem = PDDLReader().parse_problem(domain_file, problem_file)
        with OneshotPlanner(name='fast-downward-opt', problem_kind=problem.kind) as planner:
            result = planner.solve(problem)
        if result.plan is None:
            return None
        return [(a.action.name, [str(p) for p in a.actual_parameters]) for a in result.plan.actions]
    finally:
        os.unlink(problem_file)
