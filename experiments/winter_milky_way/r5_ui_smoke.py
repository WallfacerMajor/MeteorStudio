"""Small-window Tk coordinate regression for nebula controls and optional glow."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from app import WinterMilkyWayApp


def _visible_in_scroller(app, widget):
    scroller = app.control_scroller
    for _ in range(40):
        app.update()
        top = scroller.winfo_rooty()
        bottom = top+scroller.winfo_height()
        center = widget.winfo_rooty()+widget.winfo_height()/2
        if top+8 <= center <= bottom-8:
            return
        scroller.yview_scroll(3 if center > bottom else -3, "units")
    raise AssertionError("右侧小窗口无法滚动到目标控件")


def _click(widget):
    x = max(5, widget.winfo_width()//2)
    y = max(3, widget.winfo_height()//2)
    widget.event_generate("<ButtonPress-1>", x=x, y=y)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y)


def _drag(scale, fraction):
    start_x, start_y = (round(value) for value in scale.coords())
    end_x = round(scale.winfo_width()*fraction)
    scale.event_generate("<ButtonPress-1>", x=start_x, y=start_y)
    scale.event_generate("<B1-Motion>", x=end_x, y=start_y)
    scale.event_generate("<ButtonRelease-1>", x=end_x, y=start_y)


def run(report_path=None):
    app = WinterMilkyWayApp()
    try:
        app.geometry("850x580+-1600+50")
        app.attributes("-alpha", .01)
        app.update()
        assert app.glow_scale.instate(["disabled"]), "默认关闭时星晕滑块应不可操作"
        assert not app.glow_enabled.get()
        app.layer_tabs.select(1)
        app.update()
        _visible_in_scroller(app, app.emission_view_check)
        before = (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
        _click(app.emission_view_check)
        app.update()
        assert app.show_emission.get(), "星云作用区真实点击未启用"
        assert before == (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height()), "滚动/点击属性改变画布视口"
        adjusted = {}
        for key, fraction in (("emission_reach", .75), ("emission_hue", .25),
                              ("emission_saturation", .7)):
            scale = app.parameter_scales[key]
            _visible_in_scroller(app, scale)
            old = app.vars[key].get()
            _drag(scale, fraction)
            app.update()
            adjusted[key] = app.vars[key].get()
            assert 0 < adjusted[key] < 100 and abs(adjusted[key]-old) > 5, f"{key} 滑块拖动未更新数值"
        _visible_in_scroller(app, app.glow_check)
        _click(app.glow_check)
        app.update()
        assert app.glow_enabled.get() and not app.glow_scale.instate(["disabled"]), "点击星晕文字未启用强度滑块"
        assert app.preset.get() == "自定"
        _visible_in_scroller(app, app.glow_scale)
        _drag(app.glow_scale, .4)
        app.update()
        selected = app.vars["glow"].get()
        assert selected != 20, "启用后的星晕滑块点击未更新数值"
        _visible_in_scroller(app, app.glow_check)
        _click(app.glow_check)
        app.update()
        assert not app.glow_enabled.get() and app.glow_scale.instate(["disabled"])
        assert app.vars["glow"].get() == selected, "关闭星晕不能丢失所选程度"
        values = app.settings()
        assert all(key in values for key in ("emission", "emission_reach", "emission_hue",
                                              "emission_saturation", "glow_enabled", "glow"))
        report = {"status": "passed", "small_window": [app.winfo_width(), app.winfo_height()],
                  "emission_controls": ["emission", "emission_reach", "emission_hue", "emission_saturation"],
                  "emission_adjusted": adjusted, "glow_selected": selected,
                  "glow_disabled_after_toggle": app.glow_scale.instate(["disabled"])}
    finally:
        app.close()
    if report_path:
        Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="winter_r5_ui_") as temporary:
        print(json.dumps(run(Path(temporary)/"report.json"), ensure_ascii=False))
