"""Isolated real-Tk checks for control-point and laboratory UX scope."""
from __future__ import annotations

import os
import tempfile
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

from workspace_ux_stage1_smoke import click, pump, capture


def run():
    with tempfile.TemporaryDirectory(prefix="meteor-ux-stage2-") as directory:
        os.environ["APPDATA"] = str(Path(directory) / "profile")
        from control_points_workspace import ControlPointsWindow
        from laboratory_workspace import LaboratoryWindow
        from laboratory import MODES

        root = tk.Tk()
        root.geometry("320x220+30+30")
        results = {}
        try:
            control = ControlPointsWindow(root)
            control.geometry("1120x800+20+20")
            pump(root)
            assert control.add.winfo_rooty() < control.tree.winfo_rooty()
            assert control.open_project.winfo_rooty() < control.tree.winfo_rooty()
            assert control.start.winfo_rootx() >= control.tree.winfo_rootx() + control.tree.winfo_width()
            photos = tuple(str(Path(directory) / f"source_{index}.jpg") for index in range(2))
            with patch("control_points_workspace.filedialog.askopenfilenames", return_value=photos):
                click(root, control.add)
            assert len(control.images) == 2 and control.start.instate(["!disabled"])
            assert control.stop.instate(["disabled"])
            capture(root, control, "control-points.png")
            results["control_points_top_files_right_run"] = True
            control.destroy()
            pump(root)

            for mode in MODES:
                lab = LaboratoryWindow(root, mode)
                lab.geometry("1000x720+20+20")
                pump(root)
                assert lab.add_button.winfo_rooty() < lab.files.winfo_rooty()
                assert lab.open_button.winfo_rooty() < lab.files.winfo_rooty()
                assert lab.start_button.winfo_rootx() >= lab.files.winfo_rootx() + lab.files.winfo_width()
                assert MODES[mode][0] in lab.summary.get()
                with patch("laboratory_workspace.filedialog.askopenfilenames", return_value=photos):
                    click(root, lab.add_button)
                assert len(lab.paths) == 2 and lab.start_button.instate(["!disabled"])
                assert "2 张" in lab.summary.get() and "执行时选择目录" in lab.summary.get()
                lab.destination.set(str(Path(directory) / "output"))
                assert str(Path(directory) / "output") in lab.summary.get()
                capture(root, lab, f"laboratory-{mode}.png")
                results[f"laboratory_{mode}_summary"] = True
                lab.destroy()
                pump(root)
        finally:
            root.destroy()
        return results


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=2))
