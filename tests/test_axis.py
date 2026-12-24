from __future__ import annotations

import abc
import copy

import numpy as np
import pytest
from pytest import approx

import boost_histogram as bh


@pytest.mark.parametrize(
    ("axis", "args", "opt", "kwargs"),
    [
        (bh.axis.Regular, (1, 2, 3), "", {}),
        (bh.axis.Regular, (1, 2, 3), "u", {}),
        (bh.axis.Regular, (1, 2, 3), "o", {}),
        (bh.axis.Regular, (1, 2, 3), "uo", {}),
        (bh.axis.Regular, (1, 2, 3), "g", {}),
        (bh.axis.Regular, (1, 2, 3), "", {"circular": True}),
        (bh.axis.Regular, (1, 2, 3), "", {"transform": bh.axis.transform.log}),
        (bh.axis.Regular, (1, 2, 3), "", {"transform": bh.axis.transform.sqrt}),
        (bh.axis.Regular, (1, 2, 3), "", {"transform": bh.axis.transform.Pow(1)}),
        (bh.axis.Variable, ((1, 2, 3),), "", {}),
        (bh.axis.Variable, ((1, 2, 3),), "u", {}),
        (bh.axis.Variable, ((1, 2, 3),), "o", {}),
        (bh.axis.Variable, ((1, 2, 3),), "uo", {}),
        (bh.axis.Variable, ((1, 2, 3),), "g", {}),
        (bh.axis.Variable, ((1, 2, 3),), "", {"circular": True}),
        (bh.axis.Integer, (1, 2), "", {}),
        (bh.axis.Integer, (1, 2), "u", {}),
        (bh.axis.Integer, (1, 2), "o", {}),
        (bh.axis.Integer, (1, 2), "uo", {}),
        (bh.axis.Integer, (1, 2), "g", {}),
        (bh.axis.Integer, (1, 2), "", {"circular": True}),
        (bh.axis.IntCategory, ((1, 2, 3),), "", {}),
        (bh.axis.IntCategory, ((1, 2, 3),), "o", {}),
        (bh.axis.IntCategory, ((1, 2, 3),), "g", {}),
        (bh.axis.IntCategory, ((1, 2, 3),), "go", {}),
        (bh.axis.IntCategory, ((),), "g", {}),
        (bh.axis.StrCategory, (tuple("ABC"),), "", {}),
        (bh.axis.StrCategory, (tuple("ABC"),), "o", {}),
        (bh.axis.StrCategory, (tuple("ABC"),), "g", {}),
        (bh.axis.StrCategory, (tuple("ABC"),), "go", {}),
        (bh.axis.StrCategory, ((),), "g", {}),
    ],
)
def test_metadata(axis, args, opt, kwargs):
    for m in ("foo", 64, {"one": 1}):
        if "u" in opt:
            kwargs["underflow"] = False
        if "o" in opt:
            kwargs["overflow"] = False
        if "g" in opt:
            kwargs["growth"] = True
        kwargs["metadata"] = m

        assert axis(*args, **kwargs).metadata is m
        mcopy = copy.deepcopy(m)
        assert axis(*args, **kwargs).metadata == m
        assert axis(*args, **kwargs).metadata == mcopy
        assert axis(*args, **kwargs).metadata != "bar"
        assert axis(*args, **kwargs) == axis(*args, **kwargs)
        assert axis(*args, **kwargs) != axis(*args, metadata="bar")

    del kwargs["metadata"]

    ax = axis(*args, __dict__={"metadata": 3, "other": 2})
    assert ax.metadata == 3
    assert ax.other == 2

    del ax.__dict__
    assert ax.__dict__ == {}
    assert ax.metadata is None

    ax.__dict__ = {"metadata": 5}
    assert ax.__dict__ == {"metadata": 5}
    assert ax.metadata == 5

    # Python 2 did not allow mixing ** and kw
    new_kwargs = copy.copy(kwargs)
    new_kwargs["__dict__"] = {"something": 2}
    new_kwargs["metadata"] = 3
    with pytest.raises(KeyError):
        axis(*args, **new_kwargs)

    new_kwargs = copy.copy(kwargs)
    new_kwargs["__dict__"] = {"metadata": 2}
    new_kwargs["metadata"] = 3
    with pytest.raises(KeyError):
        axis(*args, **new_kwargs)


# The point of this ABC is to force all the tests listed here to be implemented
# for each axis type. Pytest instantiates these test classes for us, so missing
# one really does fail the test.
class Axis(abc.ABC):
    @abc.abstractmethod
    def test_init(self):
        pass

    @abc.abstractmethod
    def test_traits(self):
        pass

    @abc.abstractmethod
    def test_equal(self):
        pass

    @abc.abstractmethod
    def test_len(self):
        pass

    @abc.abstractmethod
    def test_repr(self):
        pass

    @abc.abstractmethod
    def test_getitem(self):
        pass

    @abc.abstractmethod
    def test_iter(self):
        pass

    @abc.abstractmethod
    def test_index(self):
        pass

    @abc.abstractmethod
    def test_edges_centers_widths(self):
        pass


class TestRegular(Axis):
    def test_init(self):
        # Should not throw
        bh.axis.Regular(1, 1.0, 2.0)
        bh.axis.Regular(1, 1.0, 2.0, metadata="ra")
        bh.axis.Regular(1, 1.0, 2.0, underflow=False)
        bh.axis.Regular(1, 1.0, 2.0, underflow=False, overflow=False, metadata="ra")
        bh.axis.Regular(1, 1.0, 2.0, metadata=0)
        bh.axis.Regular(1, 1.0, 2.0, transform=bh.axis.transform.log)
        bh.axis.Regular(1, 1.0, 2.0, transform=bh.axis.transform.sqrt)
        bh.axis.Regular(1, 1.0, 2.0, transform=bh.axis.transform.Pow(1.5))

        with pytest.raises(TypeError):
            bh.axis.Regular()
        with pytest.raises(TypeError):
            bh.axis.Regular(overflow=False, underflow=False)
        with pytest.raises(TypeError):
            bh.axis.Regular(1)
        with pytest.raises(TypeError):
            bh.axis.Regular(1, 1.0)
        with pytest.raises(ValueError):
            bh.axis.Regular(0, 1.0, 2.0)
        with pytest.raises(TypeError):
            bh.axis.Regular("1", 1.0, 2.0)

        with pytest.raises(TypeError):
            bh.axis.Regular(-1, 1.0, 2.0)

        with pytest.raises(ValueError):
            bh.axis.Regular(1, 1.0, 1.0)

        with pytest.raises(TypeError):
            bh.axis.Regular(1, 1.0, 2.0, bad_keyword="ra")
        with pytest.raises(TypeError):
            bh.axis.Regular(1, 1.0, 2.0, transform=lambda _: 2)
        with pytest.raises(TypeError):
            bh.axis.Regular(1, 1.0, 2.0, transform=bh.axis.transform.Pow)

    def test_traits(self):
        STD_TRAITS = {"continuous": True, "ordered": True}

        ax = bh.axis.Regular(1, 2, 3)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(underflow=True, overflow=True, **STD_TRAITS)

        ax = bh.axis.Regular(1, 2, 3, overflow=False)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(underflow=True, **STD_TRAITS)

        ax = bh.axis.Regular(1, 2, 3, underflow=False)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(overflow=True, **STD_TRAITS)

        ax = bh.axis.Regular(1, 2, 3, underflow=False, overflow=False)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(**STD_TRAITS)

        ax = bh.axis.Regular(1, 2, 3, growth=True)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(
            underflow=True, overflow=True, growth=True, **STD_TRAITS
        )

    def test_equal(self):
        a = bh.axis.Regular(4, 1.0, 2.0)
        assert a == bh.axis.Regular(4, 1.0, 2.0)
        assert a != bh.axis.Regular(3, 1.0, 2.0)
        assert a != bh.axis.Regular(4, 1.1, 2.0)
        assert a != bh.axis.Regular(4, 1.0, 2.1)
        assert a != object()
        assert a != object()  # __eq__ and __ne__ are separately implemented

        # metadata compare
        assert bh.axis.Regular(1, 2, 3, metadata=1) == bh.axis.Regular(
            1, 2, 3, metadata=1
        )
        assert bh.axis.Regular(1, 2, 3, metadata=1) != bh.axis.Regular(
            1, 2, 3, metadata="1"
        )
        assert bh.axis.Regular(1, 2, 3, metadata=1) != bh.axis.Regular(
            1, 2, 3, metadata=[1]
        )

    def test_len(self):
        a = bh.axis.Regular(4, 1.0, 2.0)
        assert len(a) == 4
        assert a.size == 4
        assert a.extent == 6

    def test_repr(self):
        ax = bh.axis.Regular(4, 1.1, 2.2)
        assert repr(ax) == "Regular(4, 1.1, 2.2)"

        ax = bh.axis.Regular(4, 1.1, 2.2, metadata="ra")
        assert repr(ax) == "Regular(4, 1.1, 2.2, metadata='ra')"

        ax = bh.axis.Regular(4, 1.1, 2.2, underflow=False)
        assert repr(ax) == "Regular(4, 1.1, 2.2, underflow=False)"

        ax = bh.axis.Regular(4, 1.1, 2.2, metadata="ra", overflow=False)
        assert repr(ax) == "Regular(4, 1.1, 2.2, overflow=False, metadata='ra')"

        ax = bh.axis.Regular(4, 1.1, 2.2, metadata="ra", circular=True)
        assert repr(ax) == "Regular(4, 1.1, 2.2, circular=True, metadata='ra')"

        ax = bh.axis.Regular(4, 1.1, 2.2, transform=bh.axis.transform.log)
        assert repr(ax) == "Regular(4, 1.1, 2.2, transform=log)"
        # TODO: Add caching so that an extracted functional transform actually works

        ax = bh.axis.Regular(3, 1.1, 2.2, transform=bh.axis.transform.sqrt)
        assert repr(ax) == "Regular(3, 1.1, 2.2, transform=sqrt)"

        ax = bh.axis.Regular(4, 1.1, 2.2, transform=bh.axis.transform.Pow(0.5))
        assert repr(ax) == "Regular(4, 1.1, 2.2, transform=pow(0.5))"

    def test_repr_large_bin_count(self):
        # A large bin count must print as an integer, not "1e+06"
        ax = bh.axis.Regular(1_000_000, 0, 1)
        assert repr(ax) == "Regular(1000000, 0, 1)"

    def test_copy_does_not_alias_metadata(self):
        a = bh.axis.Regular(3, 0, 1)
        b = copy.copy(a)
        b.label = "x"
        assert a.metadata is None

    def test_getitem(self):
        a = bh.axis.Regular(2, 1.0, 2.0)
        ref = [1.0, 1.5, 2.0]
        for i in range(2):
            assert a.bin(i) == approx(ref[i : i + 2])
            assert a[i] == approx(ref[i : i + 2])

        assert a[-1] == a[1]
        with pytest.raises(IndexError):
            a[2]

        assert a.bin(-1)[0] == -np.inf
        assert a.bin(2)[1] == np.inf

        assert a[bh.underflow] == approx(a.bin(-1))
        assert a[bh.overflow] == approx(a.bin(2))

        with pytest.raises(IndexError):
            a.bin(-2)
        with pytest.raises(IndexError):
            a.bin(3)

    def test_iter(self):
        a = bh.axis.Regular(2, 1.0, 2.0)
        ref = [(1.0, 1.5), (1.5, 2.0)]
        assert np.asarray(a) == approx(np.array(ref))

    def test_index(self):
        a = bh.axis.Regular(4, 1.0, 2.0)

        assert a.index(-1) == -1
        assert a.index(0.99) == -1
        assert a.index(1.0) == 0
        assert a.index(1.249) == 0
        assert a.index(1.250) == 1
        assert a.index(1.499) == 1
        assert a.index(1.500) == 2
        assert a.index(1.749) == 2
        assert a.index(1.750) == 3
        assert a.index(1.999) == 3
        assert a.index(2.000) == 4
        assert a.index(20) == 4

    def test_reversed_index(self):
        a = bh.axis.Regular(4, 2.0, 1.0)

        assert a.index(-1) == 4
        assert a.index(0.99) == 4
        assert a.index(1.0) == 4
        assert a.index(1.249) == 3
        assert a.index(1.250) == 3
        assert a.index(1.499) == 2
        assert a.index(1.500) == 2
        assert a.index(1.749) == 1
        assert a.index(1.750) == 1
        assert a.index(1.999) == 0
        assert a.index(2.000) == 0
        assert a.index(20) == -1

    def test_sqrt_transform(self):
        a = bh.axis.Regular(10, 0, 10, transform=bh.axis.transform.sqrt)
        # Edges: 0. ,  0.1,  0.4,  0.9,  1.6,  2.5,  3.6,  4.9,  6.4,  8.1, 10.

        assert a.index(-100) == 10  # Always in overflow bin
        assert a.index(-1) == 10  # When transform is invalid
        assert a.index(0) == 0
        assert a.index(0.15) == 1
        assert a.index(0.5) == 2
        assert a.index(1) == 3
        assert a.index(1.7) == 4
        assert a.index(9) == 9
        assert a.index(11) == 10
        assert a.index(1000) == 10

        assert a.bin(0)[0] == approx(0)
        assert a.bin(1)[0] == approx(0.1)
        assert a.bin(1)[1] == approx(0.4)
        assert a.bin(2)[0] == approx(0.4)

    def test_log_transform(self):
        a = bh.axis.Regular(2, 1e0, 1e2, transform=bh.axis.transform.log)

        assert a.index(-1) == 2
        assert a.index(0.99) == -1
        assert a.index(1.001) == 0
        assert a.index(9.99) == 0
        assert a.index(10.01) == 1
        assert a.index(99.9) == 1
        assert a.index(100.01) == 2
        assert a.index(1000.1) == 2

        assert a.bin(0)[0] == approx(1e0)
        assert a.bin(1)[0] == approx(1e1)
        assert a.bin(1)[1] == approx(1e2)

    def test_pow_transform(self):
        a = bh.axis.Regular(2, 1.0, 9.0, transform=bh.axis.transform.Pow(0.5))

        assert a.index(-1) == 2
        assert a.index(0.99) == -1
        assert a.index(1.0) == 0
        assert a.index(3.99) == 0
        assert a.index(4.0) == 1
        assert a.index(8.99) == 1
        assert a.index(9) == 2
        assert a.index(1000) == 2

        assert a.bin(0)[0] == approx(1.0)
        assert a.bin(1)[0] == approx(4.0)
        assert a.bin(1)[1] == approx(9.0)

    def test_edges_centers_widths(self):
        a = bh.axis.Regular(2, 0, 1)
        assert a.edges == approx([0, 0.5, 1])
        assert a.centers == approx([0.25, 0.75])
        assert a.widths == approx([0.5, 0.5])


class TestCircular(Axis):
    def test_init(self):
        # Should not throw
        bh.axis.Regular(1, 2, 3, circular=True)
        bh.axis.Regular(1, 2, 3, metadata="pa", circular=True)

        with pytest.raises(TypeError):
            bh.axis.Regular(1, 2, 3, "pa", circular=True)

        with pytest.raises(TypeError):
            bh.axis.Regular(circular=True)
        with pytest.raises(TypeError):
            bh.axis.Regular(1, circular=True)
        with pytest.raises(TypeError):
            bh.axis.Regular(1, -1, circular=True)
        with pytest.raises(TypeError):
            bh.axis.Regular(-1, circular=True)
        with pytest.raises(TypeError):
            bh.axis.Regular(1, 1.0, metadata=1, circular=True)
        with pytest.raises(TypeError):
            bh.axis.Regular("1", circular=True)

    def test_traits(self):
        ax = bh.axis.Regular(1, 2, 3, circular=True)
        assert isinstance(ax, bh.axis.Regular)
        assert ax.traits == bh.axis.Traits(
            overflow=True, circular=True, continuous=True, ordered=True
        )

    def test_equal(self):
        a = bh.axis.Regular(4, 0.0, 1.0, circular=True)
        assert a == bh.axis.Regular(4, 0, 1, circular=True)
        assert a != bh.axis.Regular(2, 0, 1, circular=True)
        assert isinstance(a, bh.axis.Regular)

    def test_len(self):
        assert len(bh.axis.Regular(4, 0.0, 1.0, circular=True)) == 4
        assert bh.axis.Regular(4, 0.0, 1.0, circular=True).size == 4
        assert bh.axis.Regular(4, 0.0, 1.0, circular=True).extent == 5

    def test_repr(self):
        ax = bh.axis.Regular(4, 1.1, 2.2, circular=True)
        assert repr(ax) == "Regular(4, 1.1, 2.2, circular=True)"

        ax = bh.axis.Regular(4, 1.1, 2.2, metadata="hi", circular=True)
        assert repr(ax) == "Regular(4, 1.1, 2.2, circular=True, metadata='hi')"

    def test_getitem(self):
        a = bh.axis.Regular(2, 1, 1 + np.pi * 2, circular=True)
        ref = [1.0, 1.0 + np.pi, 1.0 + 2.0 * np.pi]
        for i in range(2):
            assert a.bin(i) == approx(ref[i : i + 2])
            assert a[i] == approx(ref[i : i + 2])

        assert a[-1] == a[1]
        with pytest.raises(IndexError):
            a[2]

        with pytest.raises(IndexError):
            a[bh.underflow]

        assert a[bh.overflow] == approx(a.bin(2))

        assert a.bin(2)[0] == approx(1 + 2 * np.pi)
        assert a.bin(2)[1] == approx(1 + 3 * np.pi)

        with pytest.raises(IndexError):
            a.bin(-1)  # no underflow
        with pytest.raises(IndexError):
            a.bin(3)

    def test_iter(self):
        a = bh.axis.Regular(2, 1, 2, circular=True)
        ref = [(1, 1.5), (1.5, 2)]
        assert np.asarray(a) == approx(np.array(ref))

    def test_index(self):
        a = bh.axis.Regular(4, 1, 1 + np.pi * 2, circular=True)
        d = 0.5 * np.pi
        assert a.index(0.99 - 4 * d) == 3
        assert a.index(0.99 - 3 * d) == 0
        assert a.index(0.99 - 2 * d) == 1
        assert a.index(0.99 - d) == 2
        assert a.index(0.99) == 3
        assert a.index(1.0) == 0
        assert a.index(1.01) == 0
        assert a.index(0.99 + d) == 0
        assert a.index(1.0 + d) == 1
        assert a.index(1.0 + 2 * d) == 2
        assert a.index(1.0 + 3 * d) == 3
        assert a.index(1.0 + 4 * d) == 0
        assert a.index(1.0 + 5 * d) == 1

    def test_edges_centers_widths(self):
        a = bh.axis.Regular(2, 0, 1, circular=True)
        assert a.edges == approx([0, 0.5, 1])
        assert a.centers == approx([0.25, 0.75])
        assert a.widths == approx([0.5, 0.5])


class TestVariable(Axis):
    def test_init(self):
        # should not raise
        bh.axis.Variable([0, 1])
        bh.axis.Variable((0, 1, 2, 3, 4))
        bh.axis.Variable([0, 1], metadata="va")
        with pytest.raises(TypeError):
            bh.axis.Variable()
        with pytest.raises(ValueError):
            bh.axis.Variable([1])
        with pytest.raises(TypeError):
            bh.axis.Variable(1)
        with pytest.raises(ValueError):
            bh.axis.Variable([1, -1])
        with pytest.raises(ValueError):
            bh.axis.Variable([1, 1])
        with pytest.raises(TypeError):
            bh.axis.Variable(["1", 2])
        with pytest.raises(TypeError):
            bh.axis.Variable([0.0, 1.0, 2.0], bad_keyword="ra")

    def test_traits(self):
        STD_TRAITS = {"continuous": True, "ordered": True}

        ax = bh.axis.Variable([1, 2, 3])
        assert isinstance(ax, bh.axis.Variable)
        assert ax.traits == bh.axis.Traits(underflow=True, overflow=True, **STD_TRAITS)

        ax = bh.axis.Variable([1, 2, 3], overflow=False)
        assert isinstance(ax, bh.axis.Variable)
        assert ax.traits == bh.axis.Traits(underflow=True, **STD_TRAITS)

        ax = bh.axis.Variable([1, 2, 3], underflow=False)
        assert isinstance(ax, bh.axis.Variable)
        assert ax.traits == bh.axis.Traits(overflow=True, **STD_TRAITS)

        ax = bh.axis.Variable([1, 2, 3], underflow=False, overflow=False)
        assert isinstance(ax, bh.axis.Variable)
        assert ax.traits == bh.axis.Traits(**STD_TRAITS)

    def test_equal(self):
        a = bh.axis.Variable([-0.1, 0.2, 0.3])
        assert a == bh.axis.Variable((-0.1, 0.2, 0.3))
        assert a != bh.axis.Variable([0, 0.2, 0.3])
        assert a != bh.axis.Variable([-0.1, 0.1, 0.3])
        assert a != bh.axis.Variable([-0.1, 0.1])

    def test_len(self):
        a = bh.axis.Variable([-0.1, 0.2, 0.3])
        assert len(a) == 2
        assert a.size == 2
        assert a.extent == 4

    def test_repr(self):
        a = bh.axis.Variable([-0.1, 0.2])
        assert repr(a) == "Variable([-0.1, 0.2])"

        a = bh.axis.Variable([-0.1, 0.2], metadata="hi")
        assert repr(a) == "Variable([-0.1, 0.2], metadata='hi')"

    def test_getitem(self):
        ref = [-0.1, 0.2, 0.3]
        a = bh.axis.Variable(ref)

        for i in range(2):
            assert a.bin(i) == approx(ref[i : i + 2])
            assert a[i] == approx(ref[i : i + 2])

        assert a[-1] == a[1]
        with pytest.raises(IndexError):
            a[2]

        assert a[bh.underflow] == approx(a.bin(-1))
        assert a[bh.overflow] == approx(a.bin(2))

        assert a.bin(-1)[0] == -np.inf
        assert a.bin(-1)[1] == ref[0]

        assert a.bin(2)[0] == ref[2]
        assert a.bin(2)[1] == np.inf

        with pytest.raises(IndexError):
            a.bin(-2)
        with pytest.raises(IndexError):
            a.bin(3)

    def test_iter(self):
        ref = [-0.1, 0.2, 0.3]
        a = bh.axis.Variable(ref)
        for i, bin in enumerate(a):
            assert bin == approx(ref[i : i + 2])

    def test_index(self):
        a = bh.axis.Variable([-0.1, 0.2, 0.3])
        assert a.index(-10.0) == -1
        assert a.index(-0.11) == -1
        assert a.index(-0.1) == 0
        assert a.index(0.0) == 0
        assert a.index(0.19) == 0
        assert a.index(0.2) == 1
        assert a.index(0.21) == 1
        assert a.index(0.29) == 1
        assert a.index(0.3) == 2
        assert a.index(0.31) == 2
        assert a.index(10) == 2

    def test_edges_centers_widths(self):
        a = bh.axis.Variable([0, 1, 3])
        assert a.edges == approx([0, 1, 3])
        assert a.centers == approx([0.5, 2])
        assert a.widths == approx([1, 2])

    def test_circular_value(self):
        # boostorg/histogram#438: fractional indices past the end were wrong
        a = bh.axis.Variable([1, 2, 5, 8], circular=True)
        assert a.value(0.5) == approx(1.5)
        assert a.value(3.5) == approx(8.5)
        assert a.value(5.5) == approx(13.5)
        assert a.value(-1) == approx(-2)


class TestInteger:
    def test_init(self):
        bh.axis.Integer(-1, 2)
        bh.axis.Integer(-1, 2, metadata="foo")
        bh.axis.Integer(-1, 2, underflow=False)
        bh.axis.Integer(-1, 2, underflow=False, overflow=False)
        bh.axis.Integer(-1, 2, growth=True)

        with pytest.raises(TypeError):
            bh.axis.Integer()
        with pytest.raises(TypeError):
            bh.axis.Integer(1)
        with pytest.raises(TypeError):
            bh.axis.Integer("1", 2)
        with pytest.raises(ValueError):
            bh.axis.Integer(2, -1)
        with pytest.raises(TypeError):
            bh.axis.Integer(-1, 2, "foo")
        with pytest.raises(TypeError):
            bh.axis.Integer(20, 30, 40)

    def test_traits(self):
        STD_TRAITS = {"ordered": True}

        ax = bh.axis.Integer(1, 3)
        assert isinstance(ax, bh.axis.Integer)
        assert ax.traits == bh.axis.Traits(underflow=True, overflow=True, **STD_TRAITS)

        # See https://github.com/boostorg/histogram/issues/305
        ax = bh.axis.Integer(1, 3, overflow=False)
        assert isinstance(ax, bh.axis.Integer)
        assert ax.traits == bh.axis.Traits(underflow=True, **STD_TRAITS)

        # See https://github.com/boostorg/histogram/issues/305
        ax = bh.axis.Integer(1, 3, underflow=False)
        assert isinstance(ax, bh.axis.Integer)
        assert ax.traits == bh.axis.Traits(overflow=True, **STD_TRAITS)

        ax = bh.axis.Integer(1, 3, underflow=False, overflow=False)
        assert isinstance(ax, bh.axis.Integer)
        assert ax.traits == bh.axis.Traits(**STD_TRAITS)

        ax = bh.axis.Integer(1, 3, growth=True)
        assert isinstance(ax, bh.axis.Integer)
        assert ax.traits == bh.axis.Traits(growth=True, **STD_TRAITS)

    def test_equal(self):
        assert bh.axis.Integer(-1, 2) == bh.axis.Integer(-1, 2)
        assert bh.axis.Integer(-1, 2) != bh.axis.Integer(-1, 2, metadata="Other")
        assert bh.axis.Integer(-1, 2, underflow=True) != bh.axis.Integer(
            -1, 2, underflow=False
        )

    def test_len(self, underflow, overflow):
        a = bh.axis.Integer(-1, 3, underflow=underflow, overflow=overflow)
        assert len(a) == 4
        assert a.size == 4
        assert a.extent == 4 + underflow + overflow

    def test_repr(self):
        a = bh.axis.Integer(-1, 1)
        assert repr(a) == "Integer(-1, 1)"

        a = bh.axis.Integer(-1, 1, metadata="hi")
        assert repr(a) == "Integer(-1, 1, metadata='hi')"

        a = bh.axis.Integer(-1, 1, metadata=2)
        assert repr(a) == "Integer(-1, 1, metadata=...)"

        a = bh.axis.Integer(-1, 1, underflow=False)
        assert repr(a) == "Integer(-1, 1, underflow=False)"

        a = bh.axis.Integer(-1, 1, overflow=False)
        assert repr(a) == "Integer(-1, 1, overflow=False)"

        a = bh.axis.Integer(-1, 1, growth=True)
        assert repr(a) == "Integer(-1, 1, growth=True)"

    def test_label(self):
        a = bh.axis.Integer(-1, 2, metadata="foo")
        assert a.metadata == "foo"
        a.metadata = "bar"
        assert a.metadata == "bar"

    def test_getitem(self):
        a = bh.axis.Integer(-1, 3)
        ref = [-1, 0, 1, 2]
        for i, r in enumerate(ref):
            assert a.bin(i) == r
            assert a[i] == r
        assert a.bin(-1) == -2
        assert a.bin(4) == 3

        assert a[bh.underflow] == approx(a.bin(-1))
        assert a[bh.overflow] == approx(a.bin(4))

    def test_iter(self):
        a = bh.axis.Integer(-1, 3)
        ref = (-1, 0, 1, 2)
        assert np.asarray(a) == approx(ref)

    def test_index(self):
        a = bh.axis.Integer(-1, 3)
        assert a.index(-3) == -1
        assert a.index(-2) == -1
        assert a.index(-1) == 0
        assert a.index(0) == 1
        assert a.index(1) == 2
        assert a.index(2) == 3
        assert a.index(3) == 4
        assert a.index(4) == 4

    def test_edges_centers_widths(self):
        a = bh.axis.Integer(1, 3)
        assert a.edges == approx([1, 2, 3])
        assert a.centers == approx([1.5, 2.5])
        assert a.widths == approx([1, 1])


class TestCategory(Axis):
    def test_init(self):
        # should not raise
        bh.axis.IntCategory([1, 2])
        bh.axis.IntCategory({1, 2})
        bh.axis.IntCategory((1, 2), metadata="foo")
        bh.axis.StrCategory(["A", "B"])
        bh.axis.StrCategory({"A", "B"})
        bh.axis.StrCategory("AB")
        bh.axis.StrCategory("AB", metadata="foo")

        with pytest.raises(TypeError):
            bh.axis.IntCategory(["A", "B"])
        with pytest.raises(TypeError):
            bh.axis.StrCategory([1, 2])

        with pytest.raises(TypeError):
            bh.axis.IntCategory([1, 2], "foo")
        with pytest.raises(TypeError):
            bh.axis.StrCategory("AB", "foo")

        with pytest.raises(TypeError):
            bh.axis.StrCategory()
        with pytest.raises(TypeError):
            bh.axis.IntCategory()
        with pytest.raises(TypeError):
            bh.axis.StrCategory([1, "2"])
        with pytest.raises(TypeError):
            bh.axis.IntCategory([1, "2"])
        with pytest.raises(TypeError):
            bh.axis.IntCategory([1, 2, 3], underflow=True)

    def test_traits(self):
        ax = bh.axis.IntCategory([1, 2, 3])
        assert isinstance(ax, bh.axis.IntCategory)
        assert ax.traits == bh.axis.Traits(overflow=True)

        ax = bh.axis.IntCategory([1, 2, 3], growth=True)
        assert isinstance(ax, bh.axis.IntCategory)
        assert ax.traits == bh.axis.Traits(growth=True)

        ax = bh.axis.StrCategory(["1", "2", "3"])
        assert isinstance(ax, bh.axis.StrCategory)
        assert ax.traits == bh.axis.Traits(overflow=True)

        ax = bh.axis.StrCategory(["1", "2", "3"], growth=True)
        assert isinstance(ax, bh.axis.StrCategory)
        assert ax.traits == bh.axis.Traits(growth=True)

    def test_equal(self):
        assert bh.axis.IntCategory([1, 2, 3]) == bh.axis.IntCategory([1, 2, 3])
        assert bh.axis.IntCategory([1, 2, 3]) != bh.axis.IntCategory([1, 3, 2])
        assert bh.axis.StrCategory(["A", "B"]) == bh.axis.StrCategory("AB")
        assert bh.axis.StrCategory(["A", "B"]) != bh.axis.StrCategory("BA")

    @pytest.mark.parametrize("ref", [[1, 2, 3], "ABC"])
    def test_len(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        assert len(a) == 3
        assert a.size == 3
        assert a.extent == 3 if growth else 4

    def test_repr(self):
        ax = bh.axis.IntCategory([1, 2, 3])
        assert repr(ax) == "IntCategory([1, 2, 3])"

        ax = bh.axis.IntCategory([1, 2, 3], metadata="foo")
        assert repr(ax) == "IntCategory([1, 2, 3], metadata='foo')"

        ax = bh.axis.StrCategory("ABC", metadata="foo")
        assert repr(ax) == "StrCategory(['A', 'B', 'C'], metadata='foo')"

    @pytest.mark.parametrize("ref", [[1, 2, 3], "ABC"])
    def test_getitem(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory

        a = Cat(ref, growth=growth)

        for i in range(3):
            assert a.bin(i) == ref[i]
            assert a[i] == ref[i]

        assert a[-1] == a[2]
        with pytest.raises(IndexError):
            a[3]

        with pytest.raises(IndexError):
            a.bin(-1)

        if growth:
            with pytest.raises(IndexError):
                a.bin(3)
        else:
            assert a.bin(3) is None

    @pytest.mark.parametrize("ref", [[1, 2, 3], ("A", "B", "C")])
    def test_iter(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        assert np.asarray(a) == approx(ref)

    @pytest.mark.parametrize(
        "ref", [[1, 2, 3, 4], ("A", "B", "C", "D")], ids=("int", "str")
    )
    def test_index(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        for i, r in enumerate(ref):
            assert a.index(r) == i
        assert a.index(ref) == approx([0, 1, 2, 3])
        assert a.index(np.reshape(ref, (2, 2))) == approx(np.array([[0, 1], [2, 3]]))

        if isinstance(ref[0], str):
            with pytest.raises(KeyError):
                a.index("E")
        else:
            with pytest.raises(KeyError):
                a.index(5)
            with pytest.raises(KeyError):
                a.index(-2)

    @pytest.mark.parametrize("ref", [[1, 2, 3], ("A", "B", "C")])
    def test_value(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        for i, r in enumerate(ref):
            assert a.value(i) == r
        assert a.value(range(3)) == approx(ref)
        values = a.value([[2, 0], [1, 1]])
        assert isinstance(values, np.ndarray)
        assert values.tolist() == [[ref[2], ref[0]], [ref[1], ref[1]]]
        if isinstance(ref[0], str):
            assert values.dtype == np.dtypes.StringDType()
        else:
            assert values.dtype == np.int32
        for past_end in (3, 2**40, (0, 3), [[2, 0], [3, 1]], np.array([2**40])):
            with pytest.raises(IndexError):
                a.value(past_end)
        assert a.value(np.int64(1)) == ref[1]
        assert a.value(np.array(1)) == ref[1]
        assert a.value(np.array([1], dtype=np.uint8)).tolist() == [ref[1]]
        empty = a.value([])
        assert empty.shape == (0,)
        assert empty.dtype == values.dtype
        with pytest.raises(IndexError):
            a.value(-1)
        for bad in (
            1.0,
            1.5,
            np.float64(1),
            [0.0, 1.0],
            np.array([1.0]),
            np.array(1.5),
            "1",
        ):
            with pytest.raises(TypeError):
                a.value(bad)

    def test_value_large_unsigned(self, growth):
        indices = np.array([0, 2**63, 2**64 - 1], dtype=np.uint64)
        strings = bh.axis.StrCategory(["A"], growth=growth)
        integers = bh.axis.IntCategory([1], growth=growth)
        with pytest.raises(IndexError):
            strings.value(indices)
        with pytest.raises(IndexError):
            integers.value(indices)
        with pytest.raises(IndexError):
            strings.value(indices[1])
        with pytest.raises(IndexError):
            integers.value(2**64)

    @pytest.mark.parametrize("ref", [[1, 2, 3], ("A", "B", "C")])
    def test_value_index_round_trip(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        indices = [[2, 0], [1, 1]]
        assert a.index(a.value(indices)).tolist() == indices

    def test_index_string_dtype_numerical(self):
        strings = np.array(["A"], dtype=np.dtypes.StringDType())
        with pytest.raises(TypeError):
            bh.axis.Regular(2, 0, 1).index(strings)

    @pytest.mark.parametrize("ref", [[1, 2, 3], ("A", "B", "C")])
    def test_value_mixed_integers(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        # NumPy promotes mixed signed and unsigned integers to float64
        assert a.value([0, np.uint64(1)]).tolist() == list(ref[:2])
        assert a.value([[0, np.uint64(1)]]).tolist() == [list(ref[:2])]
        assert a.value(np.array([0, 1], dtype=object)).tolist() == list(ref[:2])
        for past_end in ([0, np.uint64(3)], [0, 2**64], [-(2**64), 0], [-1, 0]):
            with pytest.raises(IndexError):
                a.value(past_end)
        for bad in ([0, np.uint64(1), 1.0], [0, 2**64, 1.5], [0, "1"], [[0], [1, 2]]):
            with pytest.raises(TypeError):
                a.value(bad)

    @pytest.mark.parametrize("ref", [[1, 2, 3], "ABC"])
    def test_edges_centers_widths(self, ref, growth):
        Cat = bh.axis.StrCategory if isinstance(ref[0], str) else bh.axis.IntCategory
        a = Cat(ref, growth=growth)
        assert a.edges == approx([0, 1, 2, 3])
        assert a.centers == approx([0.5, 1.5, 2.5])
        assert a.widths == approx([1, 1, 1])

    def test_non_ascii(self):
        # non-ASCII strings must round-trip through construction, indexing,
        # and fill by list/ndarray, not just scalar fill
        labels = ["é", "日本", "a"]
        a = bh.axis.StrCategory(labels)
        assert list(a) == labels
        assert a.index("é") == 0
        assert a.index("日本") == 1

        h = bh.Histogram(a)
        h.fill(["é", "日本", "a", "é"])
        assert h.view() == approx([2, 1, 1])

        h2 = bh.Histogram(bh.axis.StrCategory(labels))
        h2.fill(np.array(["é", "日本", "a", "é"]))
        assert h2.view() == approx([2, 1, 1])

        h3 = bh.Histogram(bh.axis.StrCategory(labels))
        for label in labels:
            h3.fill(label)
        assert h3.view() == approx([1, 1, 1])


class TestBoolean(Axis):
    def test_init(self):
        bh.axis.Boolean()
        bh.axis.Boolean(metadata="foo")

        with pytest.raises(TypeError):
            bh.axis.Boolean(1)

    def test_traits(self):
        ax = bh.axis.Boolean()
        assert isinstance(ax, bh.axis.Boolean)

        assert ax.traits == bh.axis.Traits(ordered=True)

    def test_equal(self):
        assert bh.axis.Boolean() == bh.axis.Boolean()
        assert bh.axis.Boolean(metadata="hi") == bh.axis.Boolean(metadata="hi")
        assert bh.axis.Boolean(metadata="hi") != bh.axis.Boolean()
        assert bh.axis.Boolean(metadata="hi") != bh.axis.Boolean(metadata="ho")

    def test_len(self):
        a = bh.axis.Boolean()
        assert len(a) == 2
        assert a.size == 2
        assert a.extent == 2

    def test_repr(self):
        a = bh.axis.Boolean()
        assert repr(a) == "Boolean()"

        a = bh.axis.Boolean(metadata="hi")
        assert repr(a) == "Boolean(metadata='hi')"

    def test_label(self):
        a = bh.axis.Boolean(metadata="foo")
        assert a.metadata == "foo"
        a.metadata = "bar"
        assert a.metadata == "bar"

    def test_getitem(self):
        a = bh.axis.Boolean()
        ref = [False, True]
        for i, r in enumerate(ref):
            assert a.bin(i) == r
            assert a[i] == r
        assert a.bin(0) == 0
        assert a.bin(1) == 1

    def test_iter(self):
        a = bh.axis.Boolean()
        ref = (False, True)
        # approx() does not support booleans; compare exactly
        assert np.asarray(a).tolist() == list(ref)

    def test_index(self):
        a = bh.axis.Boolean()
        assert a.index(False) == 0
        assert a.index(True) == 1

    def test_edges_centers_widths(self):
        a = bh.axis.Boolean()
        assert a.edges == approx([0.0, 1.0, 2.0])
        assert a.centers == approx([0.5, 1.5])
        assert a.widths == approx([1, 1])

    def test_value(self):
        a = bh.axis.Boolean()
        assert a.value(0) == 0
        assert a.value(1) == 1
        assert a.value([0, 1]) == approx([0, 1])


def test_metadata_compare_no_bool():
    # Metadata that does not give a plain bool from == must not abort
    array = np.arange(3)
    assert bh.axis.Regular(3, 0, 1, metadata=array) == bh.axis.Regular(
        3, 0, 1, metadata=array
    )
    assert bh.axis.Regular(3, 0, 1, metadata=array) != bh.axis.Regular(
        3, 0, 1, metadata=np.arange(3)
    )
    assert not bh.axis.Regular(3, 0, 1, metadata=np.arange(3)) == bh.axis.Regular(  # noqa: SIM201
        3, 0, 1, metadata=np.arange(3)
    )

    # A copy keeps the same metadata object, so it stays equal
    ax = bh.axis.Regular(3, 0, 1, metadata=array)
    assert copy.copy(ax) == ax


def test_metadata_compare_raises():
    class Bad:
        def __eq__(self, other):
            raise RuntimeError("no compare")

        __hash__ = None

    bad = Bad()
    assert bh.axis.Regular(3, 0, 1, metadata=bad) == bh.axis.Regular(
        3, 0, 1, metadata=bad
    )
    assert bh.axis.Regular(3, 0, 1, metadata=bad) != bh.axis.Regular(
        3, 0, 1, metadata=Bad()
    )


# Issue #1143 regression tests


def test_getitem_negative_wraparound():
    # Issue #1143 (B8b): ax[-size-1] used to wrap into the underflow bin
    ax = bh.axis.Regular(10, 0, 1)

    assert ax[-10] == ax[0]
    assert ax[-1] == ax[9]

    with pytest.raises(IndexError, match="-11"):
        ax[-11]
    with pytest.raises(IndexError, match="10"):
        ax[10]


def test_index_empty_sequence():
    # Issue #1143 (B9): empty sequences are not strings
    assert bh.axis.Regular(10, 0, 1).index([]).size == 0
    assert bh.axis.Regular(10, 0, 1).index(np.array([])).size == 0
    assert bh.axis.Integer(0, 5).index(()).size == 0

    # Still rejects actual strings
    with pytest.raises(TypeError):
        bh.axis.Regular(10, 0, 1).index("hi")
    with pytest.raises(TypeError):
        bh.axis.Regular(10, 0, 1).index(["hi", "ho"])

    # StrCategory still accepts empty and string input
    ax = bh.axis.StrCategory(["a", "b"])
    assert ax.index([]).size == 0
    assert ax.index(np.array([])).size == 0
    assert ax.index("a") == 0
    assert ax.index(["b", "a"]) == approx([1, 0])

    with pytest.raises(TypeError):
        ax.index([1, 2])


def test_transform_validation():
    # Issue #1143 (B14c): clear TypeErrors for invalid transform arguments
    with pytest.raises(TypeError, match=r"use Pow\(\)"):
        bh.axis.Regular(10, 1, 100, transform=bh.axis.transform.Pow)

    with pytest.raises(TypeError, match="AxisTransform"):
        bh.axis.Regular(10, 1, 100, transform="log")

    with pytest.raises(TypeError, match="AxisTransform"):
        bh.axis.Regular(10, 1, 100, transform=42)


class TestNonContiguousIndex:
    """Regression tests for gh-1143: category axis index() must honor the
    input array's memory layout (Fortran order, slices, reversed views)."""

    def test_intcategory_fortran_order(self):
        ax = bh.axis.IntCategory([1, 2, 3])
        arr = np.asfortranarray([[1, 2], [3, 1]])
        assert ax.index(arr) == approx(np.array([[0, 1], [2, 0]]))

    def test_intcategory_negative_stride(self):
        ax = bh.axis.IntCategory([1, 2, 3])
        arr = np.array([1, 2, 3, 1])[::-1]
        assert ax.index(arr) == approx([0, 2, 1, 0])

    def test_intcategory_strided(self):
        ax = bh.axis.IntCategory([1, 2, 3])
        arr = np.array([1, 2, 3, 1])[::2]
        assert ax.index(arr) == approx([0, 2])

    def test_strcategory_strided(self):
        ax = bh.axis.StrCategory(["a", "b", "c"])
        arr = np.array(["a", "b", "c", "a"])[::2]
        assert ax.index(arr) == approx([0, 2])

    def test_strcategory_negative_stride(self):
        ax = bh.axis.StrCategory(["a", "b", "c"])
        arr = np.array(["a", "b", "c"])[::-1]
        assert ax.index(arr) == approx([2, 1, 0])

    def test_strcategory_bytes_strided(self):
        ax = bh.axis.StrCategory(["a", "b", "c"])
        arr = np.array([b"a", b"b", b"c", b"a"])[::2]
        assert ax.index(arr) == approx([0, 2])


def test_to_numpy_upper_edge_nudge_direction():
    # Regression test for gh-1143: the last edge returned by to_numpy() is
    # nudged one ulp *below* the true edge, which must also hold for
    # negative and zero upper edges.
    for start, stop in [(-2, -1), (-1, 0), (1, 2)]:
        ax = bh.axis.Regular(4, start, stop)
        h = bh.Histogram(ax)
        edges = h.to_numpy()[1]
        assert edges[-1] == np.nextafter(ax.edges[-1], -np.inf)
        assert edges[-1] < stop
