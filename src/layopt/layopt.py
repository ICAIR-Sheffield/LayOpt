"""Layopt module."""

# -*- coding: utf-8 -*-
## This file forms supplementary material to the paper
## "Adaptive topology optimization of fail-safe truss structures" by
## Helen E. Fairclough Â· Linwei He Â· Tekle B. Asfaha Â· Sam Rigby

## This code has been developed based on the code of
## He, L., Gilbert, M. & Song, X. A Python script for adaptive layout
## optimization of trusses. Struct Multidisc Optim 60, 835â€“847 (2019).
## https://doi.org/10.1007/s00158-019-02226-6

import multiprocessing as mp
import multiprocessing.pool as mpp
import time
from contextlib import nullcontext
from math import ceil, isinf
from pathlib import Path

import cvxpy as cvx
import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from scipy import sparse

from layopt.classes import Parameters, Structure
from layopt.io import dict_to_df, get_date_time
from layopt.plotting import plot_truss


def calc_eq_matrix_b(
    nodes: npt.NDArray[np.float64],
    active_members: npt.NDArray[np.float64],
    dof: npt.NDArray[np.float64],
) -> sparse.coo_matrix:
    """
    Calculate equilibrium matrix B.

    Parameters
    ----------
    nodes : npt.NDArray[np.float64]
        Nodal coordinates.
    active_members : npt.NDArray[np.float64]
        Active members.
    dof : npt.NDArray
        Degrees of freedom.

    Returns
    -------
    sparse.coo_matrix
        Equilibrium matrix B.
    """
    try:
        m, n1, n2 = (
            len(active_members),
            active_members[:, 0].astype(int),
            active_members[:, 1].astype(int),
        )
    except TypeError as e:
        msg = "Missing 'active_members'"
        raise TypeError(msg) from e

    try:
        length, x, y = (
            active_members[:, 2],
            nodes[n2, 0] - nodes[n1, 0],
            nodes[n2, 1] - nodes[n1, 1],
        )
    except IndexError as e:
        msg = f"{nodes.shape=}, expected (2,{active_members.shape[1]})"
        raise IndexError(msg) from e
    except TypeError as e:
        msg = "Missing 'nodes'"
        raise TypeError(msg) from e

    try:
        d0, d1, d2, d3 = dof[n1 * 2], dof[n1 * 2 + 1], dof[n2 * 2], dof[n2 * 2 + 1]
    except IndexError as e:
        msg = f"{dof.shape=}, expected ({(active_members.shape[0],)})"
        raise IndexError(msg) from e
    except TypeError as e:
        msg = "Missing 'dof'"
        raise TypeError(msg) from e

    s = np.concatenate(
        (-x / length * d0, -y / length * d1, x / length * d2, y / length * d3)
    )
    row_id = np.concatenate((n1 * 2, n1 * 2 + 1, n2 * 2, n2 * 2 + 1))
    col_id = np.concatenate((np.arange(m), np.arange(m), np.arange(m), np.arange(m)))
    return sparse.coo_matrix((s, (row_id, col_id)), shape=(len(nodes) * 2, m))


def solve(
    structure: Structure,
    active_members: npt.NDArray[np.float64],
    active_pattern_loads: list[npt.NDArray[np.float64]],
) -> tuple[
    float,
    npt.NDArray[np.float64],
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.float64]],
    list[float],
]:
    """
    Solve linear programming problem with given connections and pattern load cases.

    Parameters
    ----------
    structure : Structure
        Object representing the structure.
    active_members : npt.NDArray[np.float64]
        Active members.
    active_pattern_loads : list[npt.NDArray[np.float64]]
        A subset of 'all_patterns' where load cases are active.

    Returns
    -------
    tuple[float, npt.NDArray[np.float64], list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]], list[float]]]
        A tuple consisting of ``volume`` (the volume of the solved problem),
        ``area`` (member areas), ``forces`` (member forces)  ``deflections``
        (virtual deflections at degrees of freedom) and ``weights`` (lagrange multipliers for compliance constraints =
        size 0 array if plastic problem is solved).
    """
    member_cost = [col[2] + structure.parameters.joint_cost for col in active_members]
    two_e_over_l = [
        2 * structure.parameters.youngs_modulus / col[2] for col in active_members
    ]
    eq_matrix_b = calc_eq_matrix_b(
        nodes=structure.nodes, active_members=active_members, dof=structure.dof
    )
    eq_matrix_b = sparse.coo_matrix(
        (eq_matrix_b.data, (eq_matrix_b.row, eq_matrix_b.col)),
        shape=eq_matrix_b.shape,
    )

    # Assigned as used within for-loop
    n_members = len(active_members)
    # ns-rse 2026-07-17 - what does a represent here? number of non-negative active members?
    a = cvx.Variable(n_members, nonneg=True, name="area")

    q_vars = []
    eq_constraints = []
    other_constraints = []
    compliance_constraints = []
    for active_pattern in active_pattern_loads:
        qi = cvx.Variable(n_members, name="q")
        q_vars.append(qi)
        eq_constraints.append(eq_matrix_b @ qi == active_pattern * structure.dof)
        if structure.parameters.avg_deflection_limit > 0:  # elastic analysis
            pi = cvx.Variable(
                n_members, nonneg=True, name="pi"
            )  # elastic potential energy variables (per-member)

            # Note: the natural phrasing of this conic constraint using a rotated cone can't be added in a vectorised
            # way, so this has been converted to a standard quadratic cone.
            x_vals = cvx.vstack([2 * qi, cvx.multiply(two_e_over_l, a) - pi])
            t_vals = cvx.multiply(two_e_over_l, a) + pi
            other_constraints += [cvx.SOC(t_vals, x_vals)]

            compliance_limit = structure.make_compliance_limit(active_pattern)
            compliance_constraints.append(cvx.sum(pi) <= compliance_limit)

        else:  # plastic analysis
            other_constraints += [
                # eq_matrix_b @ qi == active_pattern * dof,                          # equilibrium
                qi <= structure.parameters.stress_compressive * a,  # compression limit
                qi >= -structure.parameters.stress_tensile * a,  # tension limit
            ]

    objective = cvx.Minimize(member_cost @ a)
    problem = cvx.Problem(
        objective, eq_constraints + other_constraints + compliance_constraints
    )
    problem.solve(structure.parameters.cvxpy["solver"])

    vol = 0.0 if problem.value is None else problem.value
    areas = np.zeros(n_members) if a.value is None else a.value
    forces = [np.zeros(n_members) if qi.value is None else qi.value for qi in q_vars]
    weights = [
        0 if con.dual_value is None else con.dual_value
        for con in compliance_constraints
    ]

    # eq_constraints = constraints[::3]  # every third constraint is the equilibrium one
    deflections = []
    for eq_con in eq_constraints:
        dual = eq_con.dual_value
        if dual is None:
            dual = np.zeros(eq_matrix_b.shape[0])
        deflections.append(-np.array(dual))

    if vol == 0:
        deflections = [ui * 10000 for ui in deflections]

    return vol, areas, forces, deflections, weights


def stop_violation(
    nodal_coords: npt.NDArray[np.float64],
    potential_members: npt.NDArray[np.float64],
    dof: npt.NDArray[np.float64],
    stress_tensile: float,
    stress_compressive: float,
    deflections: list[npt.NDArray[np.float64]],
    joint_cost: float,
    structure: Structure,  # helen-fairclough 2026-8-12 - currently just for youngs modulus.
    weights: list[np.float64],
) -> tuple[int, float]:
    """
    Check for dual violation and add new members.

    Parameters
    ----------
    nodal_coords : npt.NDArray[np.float64]
        Nodal coordinates.
    potential_members : npt.NDArray[np.float64]
        A list of all possible members.
    dof : npt.NDArray[np.float64]
        Degrees of freedom.
    stress_tensile : float
        Tensile stress limit.
    stress_compressive : float
        Compressive stress limit.
    deflections : list[npt.NDArray[np.float64]]
        Virtual deflections at degrees of freedom.
    joint_cost : float
        Joint cost.
    structure : Structure
        The structure and parameters.
    weights : list[npt.NDArray[np.float64]]
        The weighting factors for each loadcase from the previous iteration (zero length list if plastic problem solved).

    Returns
    -------
    int
        Number of members added.
    float
        The violation of the most violated member.
    """
    lst = np.where(potential_members[:, 3] == False)[0]  # pylint: disable=singleton-comparison
    c_n = potential_members[lst]
    member_cost = c_n[:, 2] + joint_cost
    eq_matrix_b = calc_eq_matrix_b(nodal_coords, c_n, dof).tocsc()
    y = np.zeros(len(c_n))
    if len(weights) > 0:
        for uk, weight in zip(deflections, weights, strict=True):
            strains = eq_matrix_b.transpose().dot(uk)
            y += [
                0.5
                * structure.parameters.youngs_modulus
                * strains[i] ** 2
                / (weight * member_cost[i] ** 2)
                for i in range(len(c_n))
            ]
    else:  # plastic problem given
        for uk in deflections:
            yk = np.multiply(
                eq_matrix_b.transpose().dot(uk) / member_cost,
                np.array([[stress_tensile], [-stress_compressive]]),
            )
            y += np.amax(yk, axis=0)
    vio_c_n = np.where(y > 1.000)[0]
    worst_violation = (
        max(y) if len(vio_c_n) > 0 else 1.0
    )  # existing members have violation = 1.0 so cannot be less.
    vio_sort = np.flipud(np.argsort(y[vio_c_n]))
    num = ceil(0.1 * (len(potential_members) - len(c_n)))  # size of existing problem
    for i in range(min(num, len(vio_sort))):
        potential_members[lst[vio_c_n[vio_sort[i]]]][3] = True  # set member as active
    return min(num, len(vio_sort)), worst_violation


# ns-rse 2026-03-23 : Could this comment perhaps form the extended description for the function?
# add new pattern load cases primal violation
# violation criterion: check if min over active j of ||B*q[j] - f[k]*dof|| > tol
# (essentially checking if Bq-f=0)
# for each inactive load pattern, check whether any existing active solution
# q[j] already satisfies equilibrium for that load pattern. if not, pattern
# is violated and is added
def stop_primal_violation_residual(
    nodal_coords: npt.NDArray[np.float64],
    c_n: npt.NDArray[np.float64],
    forces: list[npt.NDArray[np.float64]],
    all_patterns: list[npt.NDArray[np.float64]],
    load_case_active: npt.NDArray[np.bool],
    dof: npt.NDArray[np.float64],
) -> bool:
    """
    Check for primal violation (equilibrium constraint violation) and add new load cases.

    Parameters
    ----------
    nodal_coords : npt.NDArray
        Nodal coordinates.
    c_n : npt.NDArray
        Active members.
    forces : list
        Member forces.
    all_patterns : list[npt.NDArray[np.float64]]
        All load cases.
    load_case_active : npt.NDArray[np.bool]
        For each load case, bool set to ``True`` if active, ``False`` otherwise.
    dof : npt.NDArray[np.float64]
        Degrees of freedom.

    Returns
    -------
    bool
        True if converged and no load cases added.
    """
    tol = 1e-5
    eq_matrix_b = calc_eq_matrix_b(nodal_coords, c_n, dof).tocsc()

    total_violation = np.zeros(len(all_patterns))

    # loop through all (active and inactive) pattern load cases
    for k, _ in enumerate(all_patterns):
        if load_case_active[k]:
            continue  # skip active cases

        fk_dof = all_patterns[k] * dof
        residuals = [
            np.linalg.norm(eq_matrix_b.dot(force) - fk_dof) for force in forces
        ]

        # find min of residuals over active pattern load cases
        total_violation[k] = min(residuals)

    violated = (
        total_violation > tol
    )  # true if there are violated cases need to be added
    n_to_add = max(1, ceil(len(all_patterns) / 10))  # limit on num to add

    if any(violated):
        # ns-rse 2026-03-17 : extract sorting violations to its own function
        # Sort by violation severity
        by_violation = sorted(
            [i for i in range(len(total_violation)) if total_violation[i] > tol],
            key=lambda k: total_violation[k],
            reverse=True,
        )

        if len(by_violation) == 0:
            return True

        # Active most violated load pattern
        load_case_active[by_violation[0]] = True
        violations_added_this_iter = [by_violation[0]]
        by_violation.pop(0)

        # Add distinct cases
        # distinct if violated load pattern vector (after normalisation)
        # is not parallel to added load pattern vector (after normalisation)
        # (with current loading everything should be distinct?)
        for _ in range(n_to_add - 1):
            if len(by_violation) == 0:
                break
            added_case = False
            for k in by_violation:
                fk = all_patterns[k]
                fk_norm = fk / (np.linalg.norm(fk) + 1e-12)
                distinct = True
                for j in violations_added_this_iter:
                    fj = all_patterns[j]
                    fj_norm = fj / (np.linalg.norm(fj) + 1e-12)
                    if np.dot(fk_norm, fj_norm) > 0.99:
                        distinct = False
                        break
                if distinct:
                    load_case_active[k] = True
                    violations_added_this_iter.append(k)
                    by_violation.remove(k)
                    added_case = True
                    break
            if not added_case:
                break

        return False  # cases added, keep going
    return True  # converged, terminate


# class attributes for use in `_init_worker` and `_solve_batch_load_cases`
class _WorkerState:
    """
    Per process objects for `stop_primal_violation_pattern` worker pool.
    """

    def __init__(self) -> None:
        """
        Set class attributes.

        Returns
        -------
        None
            None.
        """
        self.problem: cvx.Problem
        self.fk_dof_param: cvx.Parameter
        self.lambda_var: cvx.Variable
        self.solver: str
        self.iteration: int = -1


worker = _WorkerState()


def _init_worker(
    eq_matrix_b: sparse.coo_matrix,
    areas_nonzero: npt.NDArray[np.float64],
    stress_tensile: float,
    stress_compressive: float,
    solver: str,
) -> None:
    """
    Pool initialiser, builds CVXPY `Problem` once per worker process.

    Parameters
    ----------
    eq_matrix_b : sparse.coo_matrix
        Equilibrium matrix B.
    areas_nonzero : npt.NDArray[np.float64]
        Non-zero member areas.
    stress_tensile : float
        Tensile stress limit.
    stress_compressive : float
        Compressive stress limit.
    solver : str
        CVXPY solver name.

    Returns
    -------
    None
        None.
    """
    n_dof, n_members = eq_matrix_b.shape
    q_var = cvx.Variable(n_members, name="q")

    worker.lambda_var = cvx.Variable(nonneg=True, name="lambda")
    worker.fk_dof_param = cvx.Parameter(n_dof, name="fk_dof")

    constraints = [
        eq_matrix_b @ q_var == worker.lambda_var * worker.fk_dof_param,  # equilibrium
        q_var <= stress_compressive * areas_nonzero,  # compression limit
        q_var >= -stress_tensile * areas_nonzero,  # tension limit
    ]
    objective = cvx.Maximize(worker.lambda_var)
    worker.problem = cvx.Problem(objective, constraints)
    worker.solver = solver


def _solve_batch_load_cases(
    batch_data: tuple[
        int,
        tuple[sparse.coo_matrix, npt.NDArray[np.float64], float, float, str],
        list[tuple[int, npt.NDArray[np.float64]]],
    ],
) -> list[tuple[int, float]]:
    """
    Solve batch of load cases.

    Parameters
    ----------
    batch_data : tuple[int, tuple[sparse.coo_matrix, npt.NDArray[np.float64], float, float, str], list[tuple[int, npt.NDArray[np.float64]]]]
        Iteration ID, arguments for `_init_worker` and array of external loads.

    Returns
    -------
    list[tuple[int, float]]
        List of load case indices and load factors lambda.
    """
    iteration_id, init_args, load_case = batch_data
    # only rebuild worker if iteration has changed
    if iteration_id != worker.iteration or (
        worker.problem is not None
        and worker.fk_dof_param.shape != (init_args[0].shape[0],)
    ):
        _init_worker(*init_args)
        worker.iteration = iteration_id

    results = []
    for k, fk_dof in load_case:
        worker.fk_dof_param.value = fk_dof
        worker.problem.solve(solver=worker.solver)
        lambda_value = (
            worker.lambda_var.value if worker.lambda_var.value is not None else 0.0
        )
        results.append((k, lambda_value))

    return results


# for each inactive load pattern f[k], solve an LP to find the maximum
# load factor lambda that the current design (with fixed member areas a) can carry:
#    maximize lambda
#    subject to:
#        B*q = lambda*f[k]        (equilibrium with scaled load)
#        -sigma_c*a <= q <= sigma_t*a  (stress limits with fixed areas)
# violation criterion: check if lambda >= 1
# if so, structure can carry full load so no violation
# else structure can only carry some of the load, violation, so add load case
def stop_primal_violation_pattern(
    nodal_coords: npt.NDArray[np.float64],
    c_n: npt.NDArray[np.float64],
    areas: npt.NDArray[np.float64],
    all_patterns: list[npt.NDArray[np.float64]],
    load_case_active: npt.NDArray[np.bool],
    dof: npt.NDArray[np.float64],
    stress_tensile: float,
    stress_compressive: float,
    solver: str,
    structure: Structure,
    iteration_id: int,
    pool: mpp.Pool | None = None,
    cores: int = 1,
) -> tuple[bool, float]:
    """
    Check for primal violation (load factor structural analysis) and add new load cases.

    Parameters
    ----------
    nodal_coords : npt.NDArray[np.float64]
        Nodal coordinates.
    c_n : npt.NDArray[np.float64]
        Active members.
    areas : list[npt.NDArray[np.float64]]
        Member areas.
    all_patterns : list[npt.NDArray[np.float64]]
        All load cases.
    load_case_active : npt.NDArray[np.bool]
        For each load case, bool set to True if active, False otherwise.
    dof : npt.NDArray
        Degrees of freedom.
    stress_tensile : float
        Tensile stress limit.
    stress_compressive : float
        Compressive stress limit.
    solver : str
        CVXPY solver name.
    structure : Structure
        Details of the structure. Currently only for make_compliance_limit and youngs_modulus values.
    iteration_id : int
        Current iteration ID.
    pool : mpp.Pool | None
        Pool of worker processes for solving independent LP problems.
    cores : int
        Number of cores to use.

    Returns
    -------
    bool
        ``True`` if converged and no load cases added.
    float
        The violation value of the most violated case.
    """
    tol = 0.9999  # lambda must be >= 1 to be considered feasible
    area_tol = 1e-8  # members with area below this are treated as having zero area

    # Filter out zero area members
    nonzero_areas_bool = np.asarray(areas) > area_tol
    c_n_nonzero = c_n[nonzero_areas_bool]
    areas_nonzero = np.asarray(areas)[nonzero_areas_bool]

    eq_matrix_b = calc_eq_matrix_b(nodal_coords, c_n_nonzero, dof)
    eq_matrix_b = sparse.coo_matrix(
        (eq_matrix_b.data, (eq_matrix_b.row, eq_matrix_b.col)),
        shape=eq_matrix_b.shape,
    )

    if structure.parameters.avg_deflection_limit < 0:  # plastic design
        load_factors = np.ones(len(all_patterns))  # lambda=1 for active cases
        inactive_load_cases = [
            (k, all_patterns[k] * dof)
            for k in range(len(all_patterns))
            if not load_case_active[k]
        ]

        # solve LP problem for each inactive load case
        if inactive_load_cases:
            init_args = (
                eq_matrix_b,
                areas_nonzero,
                stress_tensile,
                stress_compressive,
                solver,
            )

            if pool is not None and len(inactive_load_cases) > 1:
                # split load cases into chunks
                n_tasks = len(inactive_load_cases)
                chunk_size = max(1, ceil(n_tasks / (cores * 4)))
                chunks = [
                    inactive_load_cases[i : i + chunk_size]
                    for i in range(0, n_tasks, chunk_size)
                ]

                batch_data = [(iteration_id, init_args, chunk) for chunk in chunks]

                # iter_with_inactive_load_cases = [
                #     (iteration_id, k, fk_dof) for k, fk_dof in inactive_load_cases
                # ]

                for batch_results in pool.imap_unordered(
                    _solve_batch_load_cases, batch_data
                ):
                    for k, lambda_value in batch_results:
                        load_factors[k] = lambda_value
            else:
                _init_worker(*init_args)
                worker.iteration = iteration_id
                for k, fk_dof in inactive_load_cases:
                    # k, lambda_value = _solve_load_factor(
                    #     (iteration_id, *load_case), shared_data
                    # )
                    worker.fk_dof_param.value = fk_dof
                    worker.problem.solve(solver=worker.solver)
                    lambda_value = (
                        worker.lambda_var.value
                        if worker.lambda_var.value is not None
                        else 0.0
                    )
                    load_factors[k] = lambda_value

        # Violation: load factor < 1 (with tolerance)
        violated = load_factors < tol
        violation_key = load_factors

    else:  # Elastic design
        violation_key = np.ones(len(all_patterns))

        filtered_nodes = np.where(np.logical_and(eq_matrix_b.getnnz(axis=1) > 0, dof))[
            0
        ]  # technically dof numbers
        removed_nodes = np.where(
            np.logical_or(eq_matrix_b.getnnz(axis=1) == 0, np.logical_not(dof))
        )[0]
        filtered_b = eq_matrix_b.tocsr()[filtered_nodes, :]
        element_stiffness = np.diag(
            [
                structure.parameters.youngs_modulus
                * areas_nonzero[i]
                / c_n_nonzero[i, 2]
                for i in range(len(areas_nonzero))
            ]
        )
        stiffness_matrix = filtered_b @ element_stiffness @ filtered_b.transpose()

        # Add extra (small) stiffness to prevent infinite deflections (i.e. singular matrices)
        # The *total* stiffness of all the springs is such that a force of load_large
        # would produce a deflection of 1000 times avg_deflection_limit
        extra_stiffness_total = structure.parameters.load_large / (
            1000 * structure.parameters.avg_deflection_limit
        )
        extra_stiffness_value = extra_stiffness_total / len(filtered_nodes)
        extra_stiffness_matrix = np.diag(
            np.array([extra_stiffness_value] * stiffness_matrix.shape[0])
        )
        stiffness_matrix = stiffness_matrix + extra_stiffness_matrix

        inv = np.linalg.inv(stiffness_matrix)

        for k, pattern in enumerate(all_patterns):
            if load_case_active[k]:
                continue  # skip active cases

            filtered_pattern = pattern[filtered_nodes]

            removed_forces = pattern[removed_nodes]
            if any(removed_forces != 0):
                violation_key[k] = 0  # force on removed node/dof, cannot be carried
                continue

            if all(filtered_pattern == 0):  # Empty load-case: always acceptable
                violation_key[k] = float("inf")
                continue

            compliance = 0.5 * (inv @ filtered_pattern).dot(filtered_pattern)

            compliance_limit = structure.make_compliance_limit(filtered_pattern)
            violation_key[k] = (
                compliance_limit / compliance
            )  # i.e. < 1 means the compliance is too large = violated

        violated = violation_key < tol

    worst_violation = np.amin(violation_key)
    worst_violation = min(worst_violation, 1.0)

    n_to_add = max(1, ceil(len(all_patterns) / 10))

    if any(violated):  # pylint: disable=too-many-nested-blocks
        # ns-rse 2026-03-17 : extract sorting violations to its own function
        # Sort by severity: lowest load factor = most violated
        by_violation = sorted(
            [i for i in range(len(violation_key)) if violated[i]],
            key=lambda k: violation_key[k],
        )

        if len(by_violation) == 0:
            return (True, worst_violation)

        # Add most violated (lowest lambda)
        most_violated_id = by_violation[0]
        load_case_active[most_violated_id] = True
        logger.info(
            f"  Adding most violated pattern {by_violation[0]}: lambda={violation_key[most_violated_id]:.3f}"
        )
        violations_added_this_iter = [by_violation[0]]
        by_violation.pop(0)

        # Add distinct cases
        # distinct if load factor is +/-10% of added load factor
        # and if violated load pattern vector (after normalisation)
        # is not parallel to added load pattern vector (after normalisation)
        # (with current loading no load pattern vectors should be parallel?)
        for _ in range(n_to_add - 1):
            if len(by_violation) == 0:
                break
            added_case = False
            for k in by_violation:
                # check if load case k has a significantly different load factor
                # from all load cases added this iteration
                distinct = True
                for j in violations_added_this_iter:
                    # check if both load factors are approx 0, only add one if so
                    if violation_key[k] < 0.01 and violation_key[j] < 0.01:
                        distinct = False
                        break
                    # if added load factor is 0 but other violated ones aren't,
                    # other violated cases are distinct
                    if violation_key[j] < 0.01:
                        continue
                    # check ratio of load factors if neither approx 0
                    lambda_ratio = violation_key[k] / (violation_key[j] + 1e-12)
                    if 0.9 < lambda_ratio < 1.1:  # Within 10% of each other
                        distinct = False
                        break
                if distinct:
                    fk = all_patterns[k]
                    fk_norm = fk / (np.linalg.norm(fk) + 1e-12)
                    distinct = True
                    for j in violations_added_this_iter:
                        fj = all_patterns[j]
                        fj_norm = fj / (np.linalg.norm(fj) + 1e-12)
                        if np.dot(fk_norm, fj_norm) > 0.99:
                            distinct = False
                            break
                if distinct:
                    load_case_active[k] = True
                    logger.info(
                        f"  Adding {len(violations_added_this_iter) + 1} distinct pattern {k}: lambda={violation_key[k]:.3f}"
                    )
                    violations_added_this_iter.append(k)
                    by_violation.remove(k)
                    added_case = True
                    break
            if not added_case:
                break

        return False, worst_violation  # cases added, keep going
    return True, worst_violation  # converged, terminate


# Main function - edited for pattern loading
def trussopt(
    parameters: Parameters,
) -> tuple[float, dict[int, float], pd.DataFrame, Structure] | None:
    """
    Main function, perform adaptive member adding procedure with multiple load cases.

    Parameters
    ----------
    parameters : Parameters
        Parameters class with all attributes for the modelling. If not already instantiated then you can pass
        ``parameters = Parameters(**config)`` if you have a dictionary of parameters stored in ``config``.

    Returns
    -------
    tuple[float, dict[int, float], pd.DataFrame, Structure]
        A tuple consisting of ``volume`` (the final volume of the solved problem) and ``member_areas_filtered``
        (dict with keys ground structure member indices and values corresponding to the final member areas of
        the solved problem), a data frame of results and the Structure object containing detailed results.
    """
    setup_start = time.process_time()
    # Instantiate the structure
    # ns-rse 2026-07-16 : unclear why mypy complains about parameters its the only required argument in the class
    # definition
    structure = Structure(parameters=parameters)  # type: ignore[call-arg]
    logger.debug(f"Domain created, convex? : {structure.convex=}")
    logger.debug(f"Node coordinates :\n{structure.nodes=}")
    logger.debug(f"Degrees of Freedom : {structure.dof=}")
    setup_end = time.process_time()
    logger.info(f"Setup took {setup_end - setup_start!s}")
    logger.info(f"    Nodes               : {len(structure.nodes)}")
    logger.info(f"    Members             : {len(structure.potential_members)}")
    logger.info(f"    Total load patterns : {len(structure.all_patterns)}")

    vol = 1e9  # arbitrary large number to initialise
    # Allows debugging to see if active_members has changed
    previous_active_members = structure.potential_members[
        structure.potential_members[:, 3].astype(bool)
    ]

    use_pool = (
        structure.primal_adaptivity
        and parameters.primal_method == "load_factor"
        and parameters.cores > 1
    )

    lower_bound = 0.0
    upper_bound = float("inf")

    # parallelise primal violation if applicable
    with (
        mp.Pool(processes=parameters.cores) if use_pool else nullcontext() as pool,
    ):
        # Start the 'member adding' loop
        for itr in range(1, 100):
            last_volume = vol

            # Get active pattern loads for current iteration
            active_pattern_loads = [
                structure.all_patterns[k]
                for k in range(len(structure.all_patterns))
                if structure.load_case_active[k]
            ]
            # Get active members/parts of matrices for current iteration
            active_members = structure.potential_members[
                structure.potential_members[:, 3] == True  # pylint: disable=singleton-comparison
            ]
            logger.debug(
                f"Itr {itr} active members changed? {active_members.shape != previous_active_members.shape}"
            )
            # solve current reduced problem
            vol, filter_areas, filter_forces, u, weights = solve(
                structure=structure,
                active_members=active_members,
                active_pattern_loads=active_pattern_loads,
            )
            if isinf(vol):
                logger.error("Infeasible problem detected")
                return None
            n_active = int(np.sum(structure.load_case_active))
            # ns-rse 2026-03-23 : Could this perhaps be debugging?
            logger.info(
                f"Iteration: {itr}, vol: {vol:.6}, bounds: {lower_bound:.6}-{upper_bound:.6} mems: {len(active_members)} active load cases:{n_active}/{len(structure.all_patterns)}"
            )

            # inner loop - adding of members based on dual violation
            # still need PMLcache? currently unused
            # PMLcache = np.copy(PML[:,3])
            n_added, dual_violation = stop_violation(
                structure.nodes,
                structure.potential_members,
                structure.dof,
                parameters.stress_tensile,
                parameters.stress_compressive,
                u,
                parameters.joint_cost,
                structure,
                weights,
            )
            lower_bound = max(lower_bound, vol / dual_violation)
            if not (0.99 * last_volume) < vol < (1.0001 * last_volume):
                continue  # small vol decrease = member adding close to convergence

            # outer loop - adding of pattern load cases based on primal violation
            # if stopPrimalViolationPattern(nodal_coords, c_n, a, structure.all_patterns, structure.load_case_active, dof, st, sc):
            #     if numAdded > 0: # only fully terminate when no members violate
            #         continue
            #     else:
            #         break

            if structure.primal_adaptivity:
                if parameters.primal_method == "residual":
                    # Use equilibrium residual check
                    converged = stop_primal_violation_residual(
                        structure.nodes,
                        active_members,
                        filter_forces,
                        structure.all_patterns,
                        structure.load_case_active,
                        structure.dof,
                    )
                elif parameters.primal_method == "load_factor":
                    # Use load factor LP
                    converged, primal_violation = stop_primal_violation_pattern(
                        structure.nodes,
                        active_members,
                        filter_areas,
                        structure.all_patterns,
                        structure.load_case_active,
                        structure.dof,
                        parameters.stress_tensile,
                        parameters.stress_compressive,
                        parameters.cvxpy["solver"],
                        structure,
                        itr,
                        pool,
                        parameters.cores,
                    )
                    upper_bound = min(
                        upper_bound,
                        vol / primal_violation
                        if primal_violation > 0
                        else float("inf"),
                    )
                # ns-rse 2026-03-17 : leaves scope for 'converged' to not be assigned if `primal_method` never matches
                if not converged:  # pylint: disable=possibly-used-before-assignment
                    continue  # Cases added, keep iterating
                if n_added > 0:
                    continue  # No cases added but members added
                break  # Both converged
            # No primal adaptivity - just check member convergence
            if n_added == 0:
                break  # Converged

    # Update the Structure active_members and active_pattern_loads
    structure.active_members = active_members
    structure.active_pattern_loads = active_pattern_loads
    final_vol = vol
    logger.info(f"Volume (filter_level = 1.0): {final_vol}")
    solve_end = time.process_time()
    logger.info("Solve took " + str(solve_end - setup_end))
    logger.info(
        f"Active patterns: {int(np.sum(structure.load_case_active))}/{len(structure.all_patterns)}"
    )
    results = {}
    for filter_level in parameters.filter_levels:
        # If we want to filter (i.e. filter_level != 1.0) then we must solve again using the reduced subset.
        if filter_level != 1.0:
            logger.info(f"Solving for filter level : {filter_level}")
            keep = [area > (filter_level * max(filter_areas)) for area in filter_areas]
            active_members = active_members[keep]
            final_vol, filter_areas, filter_forces, u, _ = solve(
                structure=structure,
                active_members=active_members,
                active_pattern_loads=active_pattern_loads,
            )
            logger.info(f"Volume (filter_level = {filter_level}): {final_vol}")
        # Build dictionary of results (the final_vol changes if we have filtered above)
        results[filter_level] = {
            "timestamp": get_date_time(),
            "problem_name": parameters.problem_name
            or f"w{parameters.width}_h{parameters.height}_n{len(parameters.loaded_points)}",
            "filter_level": filter_level,
            "width": parameters.width,
            "height": parameters.height,
            "n_load_points": len(parameters.loaded_points),
            "n_patterns_total": len(structure.all_patterns),
            "n_patterns_active": int(np.sum(structure.load_case_active)),
            "load_large": parameters.load_large,
            "load_small": parameters.load_small,
            "iterations": itr,
            "final_volume": final_vol,
            "n_members_final": len(active_members),
            "n_nodes": len(structure.nodes),
            "n_ground_structure": len(structure.potential_members),
            "cpu_time_setup": setup_end - setup_start,
            "cpu_time_solve": solve_end - setup_end,
            "primal_method": parameters.primal_method,
            "notes": parameters.notes,
        }

        # Plot results
        if parameters.plotting["run"]:
            outfile = Path(parameters.output_dir) / (
                parameters.problem_name.replace(" ", "_")
                + f"_w{parameters.width}_h{parameters.height}_n{len(parameters.loaded_points)}_filter{int(filter_level * 100)}"
            )
            if vol > 0:
                _, _ = plot_truss(
                    nodes=structure.nodes,
                    active_members=active_members,
                    areas=filter_areas,
                    forces=filter_forces,
                    threshold=max(filter_areas) * parameters.member_area_filtering,
                    title="Filtered " + str(100 * filter_level) + "%",
                    bar_thickness=parameters.plotting["bar_thickness"],
                    dpi=parameters.plotting["dpi"],
                    outfile=outfile,
                )
            else:
                logger.warning("No plot generated as volume <= 0.0")
        logger.info(f"Plotting took {time.process_time() - solve_end!s}")

    member_areas_filtered = member_area_filtering(
        active_indices=np.where(structure.potential_members[:, 3])[0],
        filter_areas=filter_areas,
        filtering_threshold=parameters.member_area_filtering,
    )
    logger.info(
        f"Area filtering at {parameters.member_area_filtering} ({100 * parameters.member_area_filtering}% of max): "
        f"{len(member_areas_filtered)} members retained"
    )
    return (vol, member_areas_filtered, dict_to_df(results), structure)


def member_area_filtering(
    active_indices: npt.NDArray[np.float64],
    filter_areas: npt.NDArray[np.float64],
    filtering_threshold: float,
) -> dict[int, float]:
    """
    Filter output members by area threshold.

    Build a dictionary of areas where keys are ground structure member indices, filtering potential members for those
    that exceed the threshold.

    Parameters
    ----------
    active_indices : npt.NDArray[np.int]
        Active indices to filter.
    filter_areas : npt.NDArray[np.float64]
        Areas to be filtered.
    filtering_threshold : float
        Filtering threshold.

    Returns
    -------
    dict[int, float]
        Dictionary of areas that exceed the threshold.
    """
    keep = filter_areas >= (max(filter_areas) * filtering_threshold)
    return {
        int(idx): float(area)
        for idx, area in zip(active_indices[keep], filter_areas[keep], strict=True)
    }
