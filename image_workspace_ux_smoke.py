"""Isolated, real Tk checks for the composite and screening UX changes."""
import os
import json
import tempfile
import time
import tkinter as tk
from pathlib import Path
from unittest.mock import patch


def settle(root, delay=.18):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        root.update()
        time.sleep(.01)


def press(root, widget):
    from toolbox_smoke import reveal_control
    reveal_control(root, widget)
    settle(root)
    x, y = widget.winfo_width() // 2, widget.winfo_height() // 2
    assert widget.winfo_ismapped() and widget.winfo_containing(widget.winfo_rootx()+x, widget.winfo_rooty()+y) is widget, widget
    widget.event_generate('<ButtonPress-1>', x=x, y=y)
    widget.event_generate('<ButtonRelease-1>', x=x, y=y)
    settle(root)


def run():
    with tempfile.TemporaryDirectory(prefix='meteor-task3-') as folder:
        os.environ['APPDATA'] = folder
        os.environ['LOCALAPPDATA'] = folder
        os.environ['METEOR_AUTOSAVE_PATH'] = str(Path(folder) / 'screening-autosave.json')
        from meteor_composer import MeteorComposer
        with patch.object(MeteorComposer, '_restore_autosave'), patch.object(MeteorComposer, '_setup_autosave'):
            app = MeteorComposer()
        try:
            report = {}
            app.autosave_path = Path(folder) / 'composer-autosave.json'
            app.show_composite_workspace()
            for size in ('1280x800', '660x500'):
                app.geometry(size + '+10+10')
                settle(app, .45)
                report['composer_'+size] = round(app.canvas.winfo_height()/app.winfo_height(), 3)
                app.control_notebook.select(app.mask_tools_tab)
                settle(app)
                assert app.canvas.winfo_height() >= .55 * app.winfo_height(), size
                assert app.mask_tools_tab._inspector_content.winfo_reqwidth() <= app.mask_tools_tab._inspector_canvas.winfo_width()+2
                assert app.tree.xview() == (0.0, 1.0)
                assert app.tree.column('switch', 'width') >= app.material_list._filename_font.measure('切换') + 12
                assert app.tree.column('status', 'width') >= app.material_list._filename_font.measure('颗') + 12
                assert not app.material_list.horizontal_scrollbar.winfo_ismapped()
                assert app.material_list._filename_text('sample-1.tif').endswith('1.tif')
                for button in ((app.file_compact_button,) if app.file_compact_button.winfo_ismapped()
                               else (app.load_project_button, app.save_project_button, app.export_button)):
                    assert button.winfo_ismapped(), (size, button.cget('text'))
                    assert 0 <= button.winfo_rootx()-app.winfo_rootx() < app.winfo_width(), (size, button.cget('text'))
                assert app.paths_toggle_button.winfo_ismapped()
                if size == '1280x800':
                    source = Path(folder) / 'aligned.tif'
                    original = Path(folder) / 'original.tif'
                    source.write_bytes(b'test')
                    original.write_bytes(b'test')
                    key = str(source)
                    app.files = [source]
                    app.original_sources[key] = original
                    tree = app.material_list.tree
                    tree.insert('', 'end', iid='0')
                    app.material_list._write_row(0, source, key, app.material_list.metadata(key))
                    settle(app)
                    x, y, width, height = tree.bbox('0', '#3')
                    assert width > 0 and tree.identify_column(x + width//2) == '#3'
                    with patch.object(app, 'switch_photo_source') as switch, \
                         patch.object(app.material_list, '_color_menu') as color, \
                         patch.object(app, 'load_selected'):
                        for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                            tree.event_generate(event, x=x+width//2, y=y+height//2)
                        settle(app)
                        switch.assert_called_once_with('0')
                        color.assert_not_called()
                        x, y, width, height = tree.bbox('0', '#2')
                        assert width > 0 and tree.identify_column(x + width//2) == '#2'
                        for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                            tree.event_generate(event, x=x+width//2, y=y+height//2)
                        settle(app)
                        color.assert_called_once()
                        switch.assert_called_once_with('0')
                    tree.delete('0')
                    app.files = []
                    app.original_sources.pop(key)
                if size == '660x500':
                    app._refresh_file_menu()
                    assert str(app.file_compact_menu.entrycget(2, 'state')) == str(app.export_button.cget('state')), (
                        app.file_compact_menu.entrycget(2, 'state'), app.export_button.cget('state'))
            app.geometry('1280x800+10+10')
            settle(app)
            app.control_notebook.select(2)
            settle(app)
            assert app.selected_tools_tab._inspector_content.winfo_reqwidth() <= app.selected_tools_tab._inspector_canvas.winfo_width()+2
            app.control_notebook.select(1)
            settle(app)
            assert app.blend_tools_tab._inspector_content.winfo_reqwidth() <= app.blend_tools_tab._inspector_canvas.winfo_width()+2
            assert not app.selected_cleanup_visible
            assert not any(w.winfo_ismapped() for w in app.selected_cleanup_widgets)
            assert app.selected_source_mode is not None
            press(app, app.selected_cleanup_button)
            assert app.selected_cleanup_visible
            assert all(w.winfo_ismapped() for w in app.selected_cleanup_widgets)
            canvas = app.selected_tools_tab._inspector_canvas
            assert app.selected_cleanup_button.winfo_rooty() >= canvas.winfo_rooty()
            assert max(w.winfo_rooty()+w.winfo_height() for w in app.selected_cleanup_widgets) <= canvas.winfo_rooty()+canvas.winfo_height()
            press(app, app.selected_cleanup_button)
            assert not app.selected_cleanup_visible
            app._refresh_batch_scope_summary(3, 7)
            assert '7 颗流星' in app.batch_scope_summary.get()
            app.open_screening_workspace()
            screening = app.screening_window
            screening.autosave_path = Path(folder) / 'screening-instance.json'
            try:
                for size in ('1280x800', '980x650'):
                    screening.geometry(size + '+10+10')
                    settle(app, .4)
                    report['screening_'+size] = round(screening.canvas.winfo_height()/screening.winfo_height(), 3)
                    assert screening.canvas.winfo_height() >= .55*screening.winfo_height(), size
                    assert screening.filter_name_entry.winfo_width() >= 100
                    assert screening.filter_status_combo.winfo_width() >= 100
                    assert screening.filter_label_combo.winfo_width() >= 130
                    assert screening.tree.xview() == (0.0, 1.0)
                    from composite_material_list import middle_elide
                    assert middle_elide('sample-1', 65, screening._tree_filename_font).endswith('-1')
                for mode in ('快速预筛', '标准两阶段', '标准＋弱迹复核', '最高精度'):
                    screening.analysis_mode.set(mode)
                    settle(app)
                    assert screening.analysis_mode_note.get(), mode
                assert screening.cancel_button.cget('text') == '暂停分析'
                assert screening.export_button.cget('text') == '导出已选'
            finally:
                screening.destroy()
            print(json.dumps(report, ensure_ascii=False))
        finally:
            try:
                if app.winfo_exists():
                    app.destroy()
            except tk.TclError:
                pass


if __name__ == '__main__':
    run()
