"""Dialog and project regressions fixed after 0.14.1."""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QMessageBox, QScrollArea  # noqa: E402

import cp2k_input_generator as plugin  # noqa: E402
from cp2k_input_generator import writer  # noqa: E402
from cp2k_input_generator.main_dialog import Cp2kInputDialog  # noqa: E402
from cp2k_input_generator.structure_panel import (  # noqa: E402
    SOURCE_CIF,
    SOURCE_MANUAL,
    SOURCE_MOLECULE,
)

from shared_fixtures import CUBIC_CIF, _FakeMol  # noqa: E402
from test_cluster_submit import _job_manager, _main_window  # noqa: E402
from test_lifecycle import _HostWindow, _LifecycleContext, clean_plugin  # noqa: E402,F401
from test_plugin import context  # noqa: E402,F401

SLAB_CIF = CUBIC_CIF.replace("_cell_length_c 4.0", "_cell_length_c 20.0").replace("'x+1/2, y+1/2, z+1/2'\n", "")


class _Atom:
    def __init__(self, symbol, charge=0, radicals=0):
        self.symbol, self.charge, self.radicals = symbol, charge, radicals

    def GetSymbol(self):
        return self.symbol

    def HasProp(self, name):
        return False

    def GetFormalCharge(self):
        return self.charge

    def GetNumRadicalElectrons(self):
        return self.radicals


def _molecule(*atoms):
    mol = _FakeMol([a.symbol for a in atoms], [[1.2 * i, 0.0, 0.0] for i in range(len(atoms))])
    mol._atoms = list(atoms)
    return mol


def _hydroxide():
    return _molecule(_Atom("O", -1), _Atom("H"))


def _nitric_oxide():
    return _molecule(_Atom("N", 0, 1), _Atom("O"))


class _Host:
    """The molecule open in MoleditPy, which the user can replace."""

    def __init__(self, molecule):
        self.molecule = molecule


@pytest.fixture
def open_dialog(qapp):
    """Open dialogs on a replaceable molecule; no 3D preview, so nothing else changes it."""
    dialogs = []

    def _open(molecule, parent=None, mark_modified=None, **settings):
        host = _Host(molecule)
        dlg = Cp2kInputDialog(
            parent=parent,
            persistent_settings={**writer.default_settings(), "auto_preview_3d": False, **settings},
            get_molecule=lambda: host.molecule,
            mark_modified=mark_modified,
        )
        dialogs.append((dlg, parent))
        return dlg, host

    yield _open
    for dlg, _ in dialogs:
        dlg.close()
        dlg.deleteLater()


@pytest.fixture
def boxes(monkeypatch):
    seen = {"information": [], "warning": []}
    for kind in seen:
        monkeypatch.setattr(QMessageBox, kind, lambda *a, _k=kind, **k: seen[_k].append(a))
    return seen


def _save_as(monkeypatch, path):
    asked = []
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: asked.append(path) or (str(path), "")
    )
    return asked


def _line(dlg, keyword):
    lines = [line.split() for line in dlg.preview.toPlainText().splitlines()]
    return [line[1:] for line in lines if line and line[0] == keyword]


# -- what leaves the dialog is the present molecule ---------------------------------


def test_save_writes_the_molecule_open_now(open_dialog, tmp_path, monkeypatch, boxes):
    dlg, host = open_dialog(_hydroxide())
    host.molecule = _molecule(_Atom("C"), _Atom("O"))
    target = tmp_path / "now.inp"
    _save_as(monkeypatch, target)
    dlg.save_input()
    text = target.read_text(encoding="utf-8")
    assert "&KIND C" in text and "&KIND H" not in text


def test_save_takes_a_supercell_that_was_not_committed(open_dialog, tmp_path, monkeypatch, boxes):
    dlg, _ = open_dialog(_hydroxide())
    dlg.structure_panel.repeat_spins[0].setValue(2)  # no editingFinished
    target = tmp_path / "super.inp"
    _save_as(monkeypatch, target)
    dlg.save_input()
    coord = target.read_text(encoding="utf-8").split("&COORD")[1].split("&END COORD")[0]
    assert len(coord.strip().splitlines()) == 1 + 4  # SCALED and two copies


def test_submit_does_not_send_the_file_of_an_older_molecule(
    open_dialog, tmp_path, monkeypatch, boxes
):
    module, calls = _job_manager()
    dlg, host = open_dialog(_hydroxide(), parent=_main_window(module))
    target = tmp_path / "job.inp"
    asked = _save_as(monkeypatch, target)
    dlg.save_input()
    host.molecule = _molecule(_Atom("C"), _Atom("O"))
    dlg.submit_to_cluster()
    assert len(asked) == 2 and calls == [(str(target), "job")]
    assert "&KIND C" in target.read_text(encoding="utf-8")


def test_copy_takes_the_molecule_open_now(open_dialog, qapp):
    dlg, host = open_dialog(_hydroxide())
    host.molecule = _molecule(_Atom("C"), _Atom("O"))
    dlg.copy_preview()
    assert "&KIND C" in qapp.clipboard().text()


def test_copy_of_an_invalid_input_is_refused(open_dialog, qapp, boxes):
    dlg, _ = open_dialog(_hydroxide())
    qapp.clipboard().setText("kept")
    dlg.eps_scf_edit.setText("junk")
    dlg.copy_preview()
    assert qapp.clipboard().text() == "kept"
    assert len(boxes["warning"]) == 1


def test_a_dialog_without_a_structure_looks_again_when_activated(open_dialog, monkeypatch):
    """Save is disabled then, so there would be no way to refresh it."""
    dlg, host = open_dialog(None)
    assert not dlg.save_button.isEnabled()
    host.molecule = _hydroxide()
    monkeypatch.setattr(dlg, "isActiveWindow", lambda: True)
    dlg.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert dlg.save_button.isEnabled()


def test_a_refused_input_is_looked_at_again_when_activated(open_dialog, monkeypatch):
    """The refusal can depend on the molecule, which the user has replaced since."""
    dlg, host = open_dialog(_molecule(_Atom("Au"), _Atom("Cl")), vdw="DFT-D2")
    assert "DFT-D2" in dlg.preview.toPlainText() and not dlg.save_button.isEnabled()
    host.molecule = _hydroxide()
    monkeypatch.setattr(dlg, "isActiveWindow", lambda: True)
    dlg.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert dlg.save_button.isEnabled()
    assert "&KIND O" in dlg.preview.toPlainText()


# -- charge and multiplicity ----------------------------------------------------------


def test_automatic_charge_of_a_molecule_in_a_typed_cell(open_dialog):
    dlg, _ = open_dialog(_hydroxide(), auto_charge=True)
    assert _line(dlg, "CHARGE") == [["-1"]]
    dlg.structure_panel.source_combo.setCurrentText(SOURCE_MANUAL)
    assert _line(dlg, "CHARGE") == [["-1"]]


def test_automatic_charge_counts_every_copy(open_dialog):
    dlg, _ = open_dialog(_hydroxide(), auto_charge=True, supercell=[2, 1, 1])
    assert _line(dlg, "CHARGE") == [["-2"]]


def test_automatic_multiplicity_counts_every_copy(open_dialog):
    dlg, _ = open_dialog(_nitric_oxide(), auto_charge=True, supercell=[2, 1, 1])
    assert _line(dlg, "MULTIPLICITY") == [["3"]]
    assert "ferromagnetic" in dlg.warning_label.text()


def test_automatic_charge_reads_the_molecule_of_the_cell(open_dialog, monkeypatch):
    """The host may hold the 3D preview of a crystal or supercell: bare atoms, no charges."""
    dlg, host = open_dialog(_hydroxide(), auto_charge=True)
    real, host.molecule = host.molecule, _molecule(_Atom("O"), _Atom("H"))
    for name in ("source_molecule", "_source_molecule"):
        monkeypatch.setattr(dlg.structure_panel, name, lambda: real, raising=False)
    dlg.update_preview()
    assert _line(dlg, "CHARGE") == [["-1"]]


def test_a_multiplicity_can_be_typed_for_a_cif(open_dialog, tmp_path):
    path = tmp_path / "bulk.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    dlg, _ = open_dialog(_nitric_oxide(), auto_charge=True)
    dlg.structure_panel.load_cif_path(str(path))
    assert _line(dlg, "MULTIPLICITY") == [["1"]]
    dlg.multiplicity_spin.setValue(5)
    dlg.cutoff_spin.setValue(500.0)
    assert _line(dlg, "MULTIPLICITY") == [["5"]]

    dlg.apply_settings(dlg.read_settings())  # the project is opened again
    assert dlg.structure_panel.source_combo.currentText() == SOURCE_CIF
    assert _line(dlg, "MULTIPLICITY") == [["5"]]

    dlg.structure_panel.source_combo.setCurrentText(SOURCE_MOLECULE)
    assert _line(dlg, "MULTIPLICITY") == [["2"]]


def test_an_ignored_formal_charge_is_flagged(open_dialog):
    dlg, _ = open_dialog(_hydroxide())
    assert _line(dlg, "CHARGE") == [["0"]]  # the default has not changed
    assert "formal charge of -1" in dlg.warning_label.text()
    dlg.auto_charge_check.setChecked(True)
    assert "formal charge" not in dlg.warning_label.text()


# -- fields -----------------------------------------------------------------------------


def test_a_fortran_exponent_is_read(open_dialog):
    dlg, _ = open_dialog(_hydroxide())
    dlg.eps_scf_edit.setText("1.0D-8")
    assert dlg.read_settings()["eps_scf"] == 1e-8
    assert dlg.save_button.isEnabled()


@pytest.mark.parametrize("typed", ["", "1,0e-8", "nan", "-1e-7"])
def test_an_unreadable_threshold_disables_save(open_dialog, typed):
    dlg, _ = open_dialog(_hydroxide())
    dlg.eps_scf_edit.setText(typed)
    assert "EPS_SCF must be" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()
    dlg.eps_scf_edit.setText("1e-7")
    assert dlg.save_button.isEnabled()


def test_the_slab_k_point_rule_can_be_switched_off(open_dialog, tmp_path):
    path = tmp_path / "slab.cif"
    path.write_text(SLAB_CIF, encoding="utf-8")
    dlg, _ = open_dialog(
        None, structure_source=SOURCE_CIF, cif_path=str(path), kpoint_mode=writer.KPOINT_MODES[1],
        kmesh=[6, 6, 3], scf_solver=writer.SCF_SOLVERS[1],
    )
    assert dlg.slab_kpoint_check.isChecked()
    assert _line(dlg, "SCHEME") == [["MONKHORST-PACK", "6", "6", "1"]]
    assert "from 3 to 1" in dlg.warning_label.text()
    dlg.slab_kpoint_check.setChecked(False)
    assert _line(dlg, "SCHEME") == [["MONKHORST-PACK", "6", "6", "3"]]
    assert dlg.read_settings()["slab_kpoints_c1"] is False


def test_large_values_are_not_clamped(open_dialog):
    values = {"multiplicity": 37, "charge": -24, "timestep": 0.1235}
    dlg, _ = open_dialog(_hydroxide(), **values)
    settings = dlg.read_settings()
    assert {key: settings[key] for key in values} == values


def test_the_dft_tab_scrolls(open_dialog):
    dlg, _ = open_dialog(_hydroxide())
    index = [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())].index("DFT")
    assert isinstance(dlg.tabs.widget(index), QScrollArea)


def test_only_an_edit_marks_the_project_modified(open_dialog):
    seen = []
    dlg, _ = open_dialog(_hydroxide(), mark_modified=lambda: seen.append(1))
    dlg.apply_settings({**dlg.read_settings(), "cutoff": 450.0})  # loading is not an edit
    assert seen == []
    dlg.cutoff_spin.setValue(500.0)
    assert len(seen) == 1


def _run_pending(qapp):
    """Let the single-shot timers fire."""
    for _ in range(10):
        qapp.processEvents()
        time.sleep(0.005)


# -- opening another project ----------------------------------------------------------------


def test_a_loaded_project_is_saved_without_opening_the_dialog(context):  # noqa: F811
    context.load_handlers[0]({"settings": {"cutoff": 777.0}})
    assert context.save_handlers[0]()["settings"]["cutoff"] == 777.0


def test_a_loaded_project_starts_from_the_defaults(context):  # noqa: F811
    plugin.current_settings["extra_dft"] = "LSD"
    context.load_handlers[0]({"settings": {"cutoff": 777.0}})
    assert plugin.current_settings["extra_dft"] == ""


def test_a_closed_dialog_is_not_touched_by_a_load(context):  # noqa: F811
    touched = []

    class _Closed:
        def isVisible(self):
            return False

        def forget_molecule(self):
            touched.append("forget")

        def apply_settings(self, settings):
            touched.append("apply")

    context.windows[plugin.WINDOW_ID] = _Closed()
    context.load_handlers[0]({"settings": {"cutoff": 777.0}})
    assert touched == []
    assert plugin.current_settings["cutoff"] == 777.0


@pytest.fixture
def host(clean_plugin, qapp):  # noqa: F811
    """The plugin with its dialog open on hydroxide, in a host that calls the handlers."""
    plugin.current_settings["auto_preview_3d"] = False
    ctx = _LifecycleContext(main_window=_HostWindow(), molecule=_hydroxide())
    plugin.initialize(ctx)
    plugin._open_dialog(None)
    dlg = ctx.windows[plugin.WINDOW_ID]
    yield ctx, dlg
    dlg.close()
    dlg.deleteLater()


def test_opening_a_project_drops_the_old_molecule(host, qapp):
    """The host calls reset and load first and restores the molecule afterwards."""
    ctx, dlg = host
    ctx.current_molecule = None
    ctx.reset_handlers[0]()
    ctx.load_handlers[0]({"settings": {"project": "co", "auto_preview_3d": False}})
    assert "&KIND" not in dlg.preview.toPlainText()
    before = ctx.modified
    ctx.current_molecule = _molecule(_Atom("C"), _Atom("O"))
    _run_pending(qapp)
    text = dlg.preview.toPlainText()
    assert "PROJECT co" in text and "&KIND C" in text and "&KIND H" not in text
    assert ctx.modified == before


def test_a_new_document_keeps_the_settings_of_an_open_dialog(host, qapp):
    ctx, dlg = host
    dlg.cutoff_spin.setValue(650.0)
    ctx.current_molecule = None
    ctx.reset_handlers[0]()
    _run_pending(qapp)
    assert "No molecule" in dlg.preview.toPlainText()
    assert not dlg.save_button.isEnabled()
    assert dlg.cutoff_spin.value() == 650.0


def test_a_dialog_closed_meanwhile_is_not_refreshed(host, qapp, monkeypatch):
    ctx, dlg = host
    ctx.reset_handlers[0]()
    dlg.close()
    calls = []
    monkeypatch.setattr(dlg, "update_preview", lambda *a: calls.append(a))
    _run_pending(qapp)
    assert calls == []
