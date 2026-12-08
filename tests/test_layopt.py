"""Tests for the layopt module."""

import os
import platform
from contextlib import nullcontext
from multiprocessing import Pool
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy import sparse
from syrupy.matchers import path_type

from layopt import layopt

GITHUB_ACTIONS = os.getenv("GITHUB_ACTIONS") == "true"
PRECISION = 6

# pylint: disable=too-many-arguments
# pylint: disable=too-many-locals
# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-lines
# pylint: disable=protected-access

np.set_printoptions(precision=PRECISION)


def round_values(to_be_rounded: Any, precision: int) -> Any:
    """
    Round values conditional on type (``float`` or ``np.ndarray``).

    Parameters
    ----------
    to_be_rounded : Any
        Parameter to be rounded.
    precision : int
        Significant digits to round to.

    Returns
    -------
        Rounded value if either ``float`` or ``np.ndarray`` is provided.
    """
    if isinstance(to_be_rounded, float):
        return round(to_be_rounded, precision)
    if isinstance(to_be_rounded, np.ndarray):
        return np.round(to_be_rounded, precision)
    return to_be_rounded


@pytest.mark.parametrize(
    ("structure_fixture"),
    [
        pytest.param(
            "input_one_by_one",
            id="1x1",
        ),
        pytest.param(
            "input_two_by_two",
            id="2x2",
        ),
        pytest.param(
            "input_three_by_six",
            id="3x6",
        ),
    ],
)
def test_calc_eq_matrix_b(
    structure_fixture: str,
    request,
    snapshot,
) -> None:
    """Test for calc_eq_matrix_b()."""
    structure = request.getfixturevalue(structure_fixture)
    result = layopt.calc_eq_matrix_b(
        nodes=structure["nodes"],
        active_members=structure["active_members"],
        dof=structure["dof"],
    )
    assert result.coords == snapshot
    assert result.ndim == snapshot
    assert result.shape == snapshot


@pytest.mark.parametrize(
    ("nodes", "active_members", "dof", "expected"),
    [
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0]]),
            np.asarray(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 2.0, 1.0, 1.0],
                    [0.0, 3.0, 1.41421356, 1.0],
                    [1.0, 2.0, 1.41421356, 1.0],
                    [1.0, 3.0, 1.0, 1.0],
                    [2.0, 3.0, 1.0, 1.0],
                ]
            ),
            np.asarray([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            IndexError,
            id="nodes too short",
        ),
        pytest.param(
            None,
            np.asarray(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 2.0, 1.0, 1.0],
                    [0.0, 3.0, 1.41421356, 1.0],
                    [1.0, 2.0, 1.41421356, 1.0],
                    [1.0, 3.0, 1.0, 1.0],
                    [2.0, 3.0, 1.0, 1.0],
                ]
            ),
            np.asarray([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            TypeError,
            id="nodes is None",
        ),
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.asarray(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 2.0, 1.0, 1.0],
                    [0.0, 3.0, 1.41421356, 1.0],
                ]
            ),
            np.asarray([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            IndexError,
            id="active_members too short",
            marks=pytest.mark.skip(
                reason="no IndexError as serves as basis for subsetting other arrays"
            ),
        ),
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            None,
            np.asarray([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            TypeError,
            id="active_members is None",
        ),
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.asarray(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 2.0, 1.0, 1.0],
                    [0.0, 3.0, 1.41421356, 1.0],
                    [1.0, 2.0, 1.41421356, 1.0],
                    [1.0, 3.0, 1.0, 1.0],
                    [2.0, 3.0, 1.0, 1.0],
                ]
            ),
            np.asarray([0.0, 0.0, 1.0, 1.0]),
            IndexError,
            id="dof too short",
        ),
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.asarray(
                [
                    [0.0, 1.0, 1.0, 1.0],
                    [0.0, 2.0, 1.0, 1.0],
                    [0.0, 3.0, 1.41421356, 1.0],
                    [1.0, 2.0, 1.41421356, 1.0],
                    [1.0, 3.0, 1.0, 1.0],
                    [2.0, 3.0, 1.0, 1.0],
                ]
            ),
            None,
            TypeError,
            id="dof is None",
        ),
    ],
)
def test_calc_eq_matrix_b_errors(
    nodes: npt.NDArray[np.float64],
    active_members: npt.NDArray[np.float64],
    dof: npt.NDArray[np.float64],
    expected,
) -> None:
    """Test for calc_eq_matrix_b()."""
    with pytest.raises(expected):
        layopt.calc_eq_matrix_b(nodes=nodes, active_members=active_members, dof=dof)


@pytest.mark.parametrize(
    ("trussopt_param_fixture", "solver_name", "support_points"),
    [
        pytest.param(
            "trussopt_param_one_by_one",
            "MOSEK",
            np.asarray([]),
            id="1x1_mosek",
        ),
        pytest.param(
            "trussopt_param_two_by_two",
            "MOSEK",
            np.asarray([]),
            id="2x2_mosek",
        ),
        pytest.param(
            "trussopt_param_three_by_six_short_cantilever",
            "MOSEK",
            np.asarray([]),
            id="short_cantilever_mosek",
        ),
        pytest.param(
            "trussopt_param_eight_by_eight_square_cantilever",
            "MOSEK",
            np.asarray([]),
            id="square_cantilever_mosek",
        ),
        pytest.param(
            "trussopt_param_three_by_one_parallel_forces",
            "MOSEK",
            np.asarray([]),
            id="parallel_forces_mosek",
        ),
        pytest.param(
            "trussopt_param_eighteen_by_four_spanning",
            "MOSEK",
            np.asarray([[0, 0, True, True], [18, 0, True, True]]),
            id="spanning_example_pinned_mosek",
        ),
        pytest.param(
            "trussopt_param_eighteen_by_four_spanning",
            "MOSEK",
            np.asarray([[0, 0, True, True], [18, 0, False, True]]),
            id="spanning_example_roller_mosek",
        ),
        pytest.param(
            "trussopt_param_one_by_one",
            "clarabel",
            np.asarray([]),
            id="1x1_clarabel",
        ),
        pytest.param(
            "trussopt_param_two_by_two",
            "clarabel",
            np.asarray([]),
            id="2x2_clarabel",
        ),
        pytest.param(
            "trussopt_param_three_by_six_short_cantilever",
            "clarabel",
            np.asarray([]),
            id="short_cantilever_clarabel",
        ),
        pytest.param(
            "trussopt_param_eight_by_eight_square_cantilever",
            "clarabel",
            np.asarray([]),
            id="square_cantilever_clarabel",
        ),
        pytest.param(
            "trussopt_param_three_by_one_parallel_forces",
            "clarabel",
            np.asarray([]),
            id="parallel_forces_clarabel",
        ),
        pytest.param(
            "trussopt_param_eighteen_by_four_spanning",
            "clarabel",
            np.asarray([[0, 0, True, True], [18, 0, True, True]]),
            marks=pytest.mark.skipif(
                platform.system() == "Darwin",
                reason="Difference in number of final members.",
            ),
            id="spanning_example_pinned_clarabel",
        ),
        pytest.param(
            "trussopt_param_eighteen_by_four_spanning",
            "clarabel",
            np.asarray([[0, 0, True, True], [18, 0, False, True]]),
            id="spanning_example_roller_clarabel",
        ),
        pytest.param(
            "trussopt_param_eighteen_by_four_spanning_elastic",
            "clarabel",
            np.asarray([[0, 0, True, True], [18, 0, True, True]]),
            id="spanning_example_elastic_clarabel",
        ),
    ],
)
def test_trussopt(
    trussopt_param_fixture: str,
    solver_name: str,
    support_points: npt.NDArray[np.float64],
    request,
    snapshot,
) -> None:
    """Regression test for layopt.trussopt()."""
    params = request.getfixturevalue(trussopt_param_fixture)
    params.cvxpy["solver"] = solver_name
    if params.cvxpy["solver"] == "MOSEK" and GITHUB_ACTIONS:
        pytest.skip(
            "MOSEK requires license so test will always fail in continuous integration"
        )

    params.support_points = support_points
    results = layopt.trussopt(parameters=params)
    # ns-rse 2026-04-15 - results is currently a tuple, the third item of which is now a dictionary of dataframe
    df = results[2]
    results = (results[0], results[1])
    # note: helen-fairclough 29/7/2026 results[3] (the structure object) is not tested, reconsider when
    # refactoring is more complete

    # fisher568 2026-09-09 override precision for tests where small platform differences
    # NB done on a test basis not platform basis to maintain one snapshot per test
    precision_overrides = {
        "spanning_example_pinned_clarabel": 5,
        "spanning_example_roller_clarabel": 5,
        "spanning_example_elastic_clarabel": 5,
    }
    test_id = request.node.callspec.id
    test_precision = precision_overrides.get(test_id, PRECISION)

    assert results == snapshot(
        matcher=path_type(
            types=(float, np.ndarray),
            replacer=lambda data, _: round_values(data, test_precision),
        ),
    )
    assert (
        df.T.reset_index(drop=True)
        .drop(["timestamp", "cpu_time_setup", "cpu_time_solve"], axis=1)
        .to_string()
        == snapshot
    )


@pytest.mark.parametrize(
    ("active_indices", "filter_areas", "filtering_threshold", "expected"),
    [
        pytest.param(
            np.asarray([0, 1]),
            np.asarray([10.0, 10.0]),
            0.1,
            {0: 10, 1: 10},
            id="Both areas exceed threshold",
        ),
        pytest.param(
            np.asarray([0, 1]),
            np.asarray([10.0, 0.9]),
            0.1,
            {0: 10},
            id="Only first area exceeds threshold",
        ),
        pytest.param(
            np.asarray([0, 1, 10, 1000]),
            np.asarray([10.0, 0.9, 500.1, 500.2]),
            0.1,
            {10: 500.1, 1000: 500.2},
            id="Last two of four exceed threshold",
        ),
    ],
)
def test_member_area_filtering(
    active_indices: npt.NDArray[np.int8],
    filter_areas: npt.NDArray[np.float64],
    filtering_threshold: float,
    expected: dict[int, np.float64],
) -> None:
    """Test for ``layopt.member_area_filtering()``."""
    assert (
        layopt.member_area_filtering(active_indices, filter_areas, filtering_threshold)
        == expected
    )


# pylint: disable=duplicate-code
@pytest.mark.skipif(
    GITHUB_ACTIONS,
    reason="mosek library requires license so test will always fail in continuous integration",
)
# multiple parametrize markers uses cartesian product
@pytest.mark.parametrize(
    "cores",
    [
        pytest.param(1, id="one_core"),
        pytest.param(4, id="four_cores"),
    ],
)
@pytest.mark.parametrize(
    "solver",
    [
        pytest.param("mosek", id="mosek"),
        pytest.param("clarabel", id="clarabel"),
    ],
)
@pytest.mark.parametrize(
    (
        "all_patterns",
        "load_case_active",
        "areas",
        "stress_tensile",
        "stress_compressive",
        "dof",
        "expected_converge",
    ),
    [
        pytest.param(
            [
                np.array(
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3.75, 0, 0, 0, 0, 0, 0, 0, -3.75]
                ),
                np.array(
                    [
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -3.75,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -0.204,
                    ]
                ),
                np.array(
                    [
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -0.204,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -3.75,
                    ]
                ),
                np.array(
                    [
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -0.204,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -0.204,
                    ]
                ),
            ],  # all_patterns
            np.asarray([True, True, True, True]),  # load_case_active
            np.ones(10),  # areas
            1,  # stress_tensile
            1,  # stress_compressive
            np.array(
                [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),  # dof
            True,  # expected converge
            id="all_active_lc_converge",
        ),
        pytest.param(
            [
                np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                np.array(
                    [
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -3.75,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        -0.204,
                    ]
                ),
            ],  # all_patterns
            np.asarray([True, False]),  # load_case_active
            np.ones(10),  # areas
            1,  # stress_tensile
            1,  # stress_compressive
            np.array(
                [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
            ),  # dof
            False,  # expected converge
            id="one_inactive_lc_no_converge",
        ),
    ],
)
def test_stop_primal_violation(
    nodes: npt.NDArray[np.float64],
    active_members: npt.NDArray[np.float64],
    all_patterns: npt.NDArray[np.float64],
    load_case_active: npt.NDArray[np.float64],
    areas: npt.NDArray[np.float64],
    stress_tensile: int,
    stress_compressive: int,
    dof: npt.NDArray[np.float64],
    solver: str,
    cores: int,
    expected_converge: bool,
) -> None:
    """Test for convergence based on whether all load cases active."""
    # `stop_primal_violation_pattern` changes `load_case_active` in place
    # so copy to ensure back to original fixture state between runs
    load_case_active = load_case_active.copy()
    use_pool = cores > 1

    with (
        Pool(processes=cores) if use_pool else nullcontext() as pool,
    ):
        actual_converge, _ = layopt.stop_primal_violation_pattern(
            nodes,
            active_members,
            areas,
            all_patterns,
            load_case_active,
            dof,
            stress_tensile,
            stress_compressive,
            solver,
            layopt.Structure(layopt.Parameters()),
            iteration_id=0,
            pool=pool,
            cores=cores,
        )
    assert actual_converge == expected_converge
    assert np.all(load_case_active) is np.bool_(
        True
    )  # checks that violating inactive load cases added


@pytest.mark.usefixtures("reset_worker_state")  # initialise and reset iteration to -1
@pytest.mark.parametrize(
    (
        "setup_iteration",
        "batch_iteration",
        "batch_areas",
        "load_case",
        "expected_call_count",
        "expected_lambda",
    ),
    [
        pytest.param(
            -1,
            1,
            np.array([1.0]),
            [(0, np.array([0.5]))],
            1,
            2.0,
            id="init_problem",
        ),
        pytest.param(
            1,
            1,
            np.array([1.0]),
            [(0, np.array([0.25]))],
            0,
            4.0,
            id="reuse_problem",
        ),
        pytest.param(
            1,
            2,
            np.array([2.0]),
            [(0, np.array([0.5]))],
            1,
            4.0,
            id="rebuild_problem",
        ),
    ],
)
@pytest.mark.parametrize(
    (
        "eq_matrix_b",
        "areas_nonzero",
        "stress_tensile",
        "stress_compressive",
        "solver",
    ),
    [
        pytest.param(
            sparse.coo_matrix(np.array([[1.0]])),
            np.array([1.0]),
            1,  # stress_tensile
            1,  # stress_compressive
            "clarabel",
            id="1_lc_basic",
        ),
    ],
)
def test_solve_batch_load_cases(
    mocker,
    setup_iteration: int,
    batch_iteration: int,
    batch_areas: npt.NDArray[np.float64],
    load_case: list[tuple[int, npt.NDArray[np.float64]]],
    expected_call_count: int,
    expected_lambda: float,
    eq_matrix_b: sparse.coo_matrix,
    areas_nonzero: npt.NDArray[np.float64],
    stress_tensile: int,
    stress_compressive: int,
    solver: str,
):
    """Test that solving batch of load cases interacts properly with `worker`."""
    setup_init_args = (
        eq_matrix_b,
        areas_nonzero,
        stress_tensile,
        stress_compressive,
        solver,
    )

    if setup_iteration != -1:
        layopt._init_worker(*setup_init_args)
        layopt.worker.iteration = setup_iteration

    batch_init_args = (
        eq_matrix_b,
        batch_areas,
        stress_tensile,
        stress_compressive,
        solver,
    )
    batch_data = (batch_iteration, batch_init_args, load_case)
    init_spy = mocker.spy(layopt, "_init_worker")

    results = layopt._solve_batch_load_cases(batch_data)
    expected_results = [(0, expected_lambda)]

    assert init_spy.call_count == expected_call_count
    assert layopt.worker.iteration == batch_iteration
    # convert results to dict for pytest.approx
    assert dict(results) == pytest.approx(dict(expected_results), rel=1e-6)


@pytest.mark.parametrize(
    (
        "structure_fixture",
        "stress_tensile",
        "stress_compressive",
        "deflections",
        "expected_num_added",
        "weights",
    ),
    [
        pytest.param(
            "input_one_by_one",
            1,  # stress_tensile
            1,  # stress_compressive
            [np.zeros(8)],  # zero deflections
            0,  # expected_num_added
            [],  # weights (none = plastic problem)
            id="none_added",
        ),
        pytest.param(
            "input_two_by_two",
            1,  # stress_tensile
            1,  # stress_compressive
            [np.ones(18) * 100],  # large deflections
            2,  # expected_num_added
            [],  # weights (none = plastic problem)
            id="large_deflections_added",
        ),
        pytest.param(
            "input_one_by_one",
            1,  # stress_tensile
            1,  # stress_compressive
            [np.zeros(8)],  # zero deflections
            0,  # expected_num_added
            [1],  # weights (none = plastic problem)
            id="elastic_none_added",
        ),
        pytest.param(
            "input_one_by_one",
            1,  # stress_tensile
            1,  # stress_compressive
            [np.ones(8) * 100],  # zero deflections
            0,  # expected_num_added
            [1],  # weights (none = plastic problem)
            id="elastic_large_deflections",
        ),
    ],
)
def test_stop_violation(
    structure_fixture: str,
    request,
    stress_tensile: float,
    stress_compressive: float,
    deflections: list[npt.NDArray[np.float64]],
    expected_num_added: int,
    weights: list[np.float64],
):
    """Test that the function sets members active correctly and returns non-negative integer."""
    structure = request.getfixturevalue(structure_fixture)
    actual_num_added, _ = layopt.stop_violation(
        nodal_coords=structure["nodes"],
        potential_members=structure["active_members"],
        dof=structure["dof"],
        stress_tensile=stress_tensile,
        stress_compressive=stress_compressive,
        deflections=deflections,
        joint_cost=0.0,
        structure=structure,
        weights=weights,  # Currently not testing elastic cases
    )
    assert isinstance(actual_num_added, int)
    assert actual_num_added >= 0
    assert actual_num_added == expected_num_added
