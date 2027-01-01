import pytest

from pyscipopt import Model, Variable


def test_direct_variable_construction_rejected():
    with pytest.raises(TypeError, match="cannot create 'Variable' instances directly"):
        Variable()


def test_transformed_variable_reuses_wrapper():
    m = Model()
    m.hideOutput()
    x = m.addVar("x", lb=0, ub=1)
    m.addCons(x <= 1)
    m.setObjective(x, "maximize")
    m.optimize()

    v1 = m.getTransformedVar(x)
    v2 = m.getTransformedVar(x)
    assert v1 is v2
    assert m.getVal(v1) == 1
