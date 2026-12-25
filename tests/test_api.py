"""Public-API hygiene and physical-constant consistency."""

import importlib
import inspect
import pkgutil

import pytest
from scipy import constants as sc

import physpy
from physpy import constants as k

# overrides of abstract base methods are documented once, on the base class
TRIVIAL_OVERRIDES = {"evaluate", "name", "rhs", "jacobian", "get_admittance", "impedance", "value_at",
                     "add"}


def _modules():
    for m in pkgutil.walk_packages(physpy.__path__, "physpy."):
        yield importlib.import_module(m.name)


def test_every_module_has_a_docstring():
    assert [m.__name__ for m in _modules() if not (m.__doc__ or "").strip()] == []


def test_every_public_class_and_function_is_documented():
    missing = []
    for mod in _modules():
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj) and not (obj.__doc__ or "").strip():
                missing.append(f"{mod.__name__}.{name}")
            if inspect.isclass(obj):
                if not (obj.__doc__ or "").strip():
                    missing.append(f"{mod.__name__}.{name}")
                for attr, member in vars(obj).items():
                    fn = member.fget if isinstance(member, property) else member
                    if attr.startswith("_") or attr in TRIVIAL_OVERRIDES or not inspect.isfunction(fn):
                        continue
                    if not (fn.__doc__ or "").strip():
                        missing.append(f"{mod.__name__}.{name}.{attr}")
    assert missing == []


def test_top_level_all_resolves_and_is_unique():
    assert len(physpy.__all__) == len(set(physpy.__all__))
    for name in physpy.__all__:
        assert hasattr(physpy, name), name


def test_subpackage_exports_resolve():
    for sub in ("mechanics", "electromagnetism", "quantum", "optics", "dynamics"):
        mod = importlib.import_module(f"physpy.{sub}")
        for name in getattr(mod, "__all__", []):
            assert hasattr(mod, name), f"physpy.{sub}.{name}"


def test_version_is_a_string():
    assert isinstance(physpy.__version__, str) and physpy.__version__.count(".") == 2


class TestConstants:
    def test_wrap_scipy(self):
        assert k.c_light == sc.c and k.hbar == sc.hbar and k.G_grav == sc.G
        assert k.k_boltzmann == sc.k and k.e_charge == sc.e

    def test_derived_values(self):
        assert 1 / k.alpha_fine == pytest.approx(137.035999, rel=1e-8)
        assert k.a_bohr == pytest.approx(5.29177210e-11, rel=1e-8)
        assert k.rydberg_energy / k.eV == pytest.approx(13.605693, rel=1e-7)
        assert k.compton_wavelength == pytest.approx(2.42631024e-12, rel=1e-8)
        assert k.sigma_stefan_boltzmann == pytest.approx(5.670374e-8, rel=1e-6)
        assert k.impedance_free_space == pytest.approx(376.730313, rel=1e-8)

    def test_identities(self):
        # a0 = hbar / (m c alpha), Ry = alpha^2 m c^2 / 2, c = 1/sqrt(eps0 mu0)
        assert k.a_bohr == pytest.approx(k.hbar / (k.m_electron * k.c_light * k.alpha_fine), rel=1e-12)
        assert k.rydberg_energy == pytest.approx(0.5 * k.alpha_fine**2 * k.m_electron * k.c_light**2, rel=1e-12)
        assert k.c_light == pytest.approx(1 / (k.epsilon_0 * k.mu_0) ** 0.5, rel=1e-9)
