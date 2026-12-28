"""Standalone comparison UI; never imports or changes the main application."""
import sys
from pathlib import Path

# The local job is a separate, headless path. Dispatch before importing Tk,
# previews or the workspace; GUI launch still follows the existing code below.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in (
        '--reduce-local-job', '--separate-star-job', '--preview-star-job'):
    try:
        if len(sys.argv) != 3:
            raise ValueError(f'用法：{sys.argv[1]} <JSON 任务文件>')
        from local_job import run_local_job, run_preview_job, run_separation_job
        commands = {'--reduce-local-job': run_local_job, '--separate-star-job': run_separation_job,
                    '--preview-star-job': run_preview_job}
        commands[sys.argv[1]](Path(sys.argv[2]))
    except Exception as error:
        # A windowed Windows build may not expose stderr to the caller.
        if len(sys.argv) == 3:
            Path(sys.argv[2]).with_suffix('.error.txt').write_text(str(error), encoding='utf-8')
        if sys.stderr is not None:
            print(str(error), file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(0)

import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tempfile
import shutil
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import ttk, filedialog, font as tkfont

import numpy as np
import psutil
import tifffile
from PIL import Image, ImageTk, ImageCms
from engine import Comparison, LazyFitsPair, read_rgb, reduce_local, reduce_siril_preview, preview_levels, write_rgb, write_reduced_tiff, write_reduced_tiff_pair, stream_preview_levels, stream_single_levels, NormalizedPreviewLevel, BoundedNpyArray, BoundedTiffArray, render_reduced_viewport, render_reduced_viewport_pair, render_strong_components, blend_strong_components, prepare_siril_preview_curve, blend_siril_preview_curve
if not getattr(sys,'frozen',False):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from runtime_log import append_runtime_log, show_runtime_log, install_log_access

ROOT = Path(sys.executable).resolve().parents[2] if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
STREAM_DISPLAY_PIXELS = 20_000_000
MIN_PIPELINE_AVAILABLE = 768 * 1024 * 1024
EXPORT_PIPELINE_PIXELS = 20_000_000


class PyramidImage:
    """PIL-compatible viewport reader backed by the same levels as live preview."""
    def __init__(self, levels, profile=None):
        self.levels = [pair[0] for pair in levels]
        self.profile = profile
        self.height, self.width = self.levels[0].shape[:2]
        self.size = (self.width, self.height)

    def resize(self, size, resample, box, cached_only=False):
        scale = size[0] / max(box[2]-box[0], 1)
        level = 0
        while level+1 < len(self.levels) and scale*self.width/self.levels[level+1].shape[1] <= 1:
            level += 1
        if cached_only and level == 0 and hasattr(self.levels[0], 'pair'):
            # Tk may redraw for every pan/wheel event. Its fallback must not
            # issue a native FITS read on the UI thread; the worker will later
            # replace this sampled source with the precise current viewport.
            if len(self.levels) == 1:
                return Image.new('RGB',size,(23,23,23))
            level = 1
        image = self.levels[level]
        factor_x = self.width / image.shape[1]
        factor_y = self.height / image.shape[0]
        x0=max(0,int(box[0]/factor_x));y0=max(0,int(box[1]/factor_y))
        x1=min(image.shape[1],int(np.ceil(box[2]/factor_x)))
        y1=min(image.shape[0],int(np.ceil(box[3]/factor_y)))
        pixels=image[y0:y1,x0:x1]
        tile=Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8))
        if self.profile:
            try:tile=ImageCms.profileToProfile(tile,ImageCms.ImageCmsProfile(io.BytesIO(self.profile)),ImageCms.createProfile('sRGB'),outputMode='RGB')
            except (ValueError,OSError):pass
        local_box=(max(0,min(tile.width,box[0]/factor_x-x0)),
                   max(0,min(tile.height,box[1]/factor_y-y0)),
                   max(0,min(tile.width,box[2]/factor_x-x0)),
                   max(0,min(tile.height,box[3]/factor_y-y0)))
        return tile.resize(size,resample,box=local_box)


class LargeTiffImage:
    """Readonly native TIFF with one in-memory sampled canvas placeholder."""
    def __init__(self,path,pixels,profile=None,step=8):
        self.path=Path(path)
        stat=self.path.stat()
        self.stamp=(stat.st_size,stat.st_mtime_ns)
        self.source=NormalizedPreviewLevel(pixels,np.iinfo(pixels.dtype).max)
        self.height,self.width=self.source.shape[:2]
        self.size=(self.width,self.height)
        self.profile=profile
        self.step=step
        sampled=self.source[::step,::step]
        preview=Image.fromarray(np.rint(np.clip(sampled,0,1)*255).astype(np.uint8))
        if profile:
            try:preview=ImageCms.profileToProfile(
                preview,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                ImageCms.createProfile('sRGB'),outputMode='RGB')
            except (ValueError,OSError):pass
        self.preview=preview
        self.validate()

    def validate(self):
        try:
            stat=self.path.stat()
            current=(stat.st_size,stat.st_mtime_ns)
        except OSError:
            current=None
        if current!=self.stamp:
            raise ValueError('输入 TIFF 已变化，请重新打开照片；现有画面已保留')

    def resize(self,size,resample,box):
        local_box=tuple(value/self.step for value in box)
        return self.preview.resize(size,resample,box=local_box)


class ZeroViewport:
    """A bounded zero background for the existing native-area identity kernel."""
    def __init__(self,shape):
        self.shape=shape
        self.ndim=3

    def __getitem__(self,rows):
        start,stop,_=rows.indices(self.shape[0])
        return np.broadcast_to(np.float32(0),(stop-start,self.shape[1],3))


class ViewportArray:
    """A lazy ROI so full-frame fit preview still reads only bounded strips."""
    def __init__(self, source, x0, y0, x1, y1):
        self.source = source
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.shape = (y1-y0, x1-x0, 3)
        self.ndim = 3

    def __getitem__(self, rows):
        if not isinstance(rows, slice):
            raise TypeError('预览视口只支持按行读取')
        start, stop, step = rows.indices(self.shape[0])
        return self.source[self.y0+start:self.y0+stop:step, self.x0:self.x1]


class App(tk.Tk):
    def __init__(self, session=None):
        super().__init__()
        self.toolbox_mode = '--toolbox' in sys.argv
        self.title('缩星 · 实验室' if self.toolbox_mode else '星野缩星 · 算法对比原型')
        self.geometry('1440x900'); self.minsize(940,600)
        self.configure(background='#242424')
        style=ttk.Style(self); style.theme_use('clam')
        style.configure('.',background='#2b2b2b',foreground='#ededed',font=('Microsoft YaHei UI',11))
        style.configure('TButton',padding=8,background='#383838')
        style.map('TButton',background=[('active','#505050')])
        style.configure('Primary.TButton',padding=8,background='#385f75',foreground='#ffffff')
        style.map('Primary.TButton',background=[('active','#477992')])
        style.configure('TEntry',fieldbackground='#383838',foreground='#ededed',insertcolor='#ededed')
        style.configure('Horizontal.TScale',background='#8d8d8d',troughcolor='#191919',borderwidth=0)
        style.configure('TCombobox',fieldbackground='#383838',background='#383838',arrowcolor='#eeeeee')
        style.map('TCombobox',fieldbackground=[('readonly','#383838')],foreground=[('readonly','#eeeeee')])
        self.option_add('*TCombobox*Listbox.background','#383838')
        self.option_add('*TCombobox*Listbox.foreground','#eeeeee')
        self.amount=tk.DoubleVar(value=55); self.mode=tk.StringVar(value='仅 Siril')
        self.view=tk.StringVar(value='三图对比'); self.status=tk.StringVar(value='')
        self.siril=tk.StringVar(value=os.environ.get('METEOR_STAR_SIRIL', r'C:\Program Files\Siril\bin\siril-cli.exe'))
        config_root = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) if os.name == 'nt' else Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home()/'.config')))
        self.config=tk.StringVar(value=str(config_root/'siril/config.1.4.ini'))
        self.events=queue.Queue(); self.running=False; self.engine=None; self.session=None
        self.images={}; self.amounts={}; self.zoom=1.; self.center=(0.,0.); self.drag=None; self.handles=[]
        self.live_pair=None;self.live_tiles={};self.live_key=None;self.live_after=None;self.live_future=None
        self.live_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='star-preview')
        self.live_fast_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='star-fast-preview')
        self.live_fast_future=None
        self.live_generation=0
        self.live_token=0
        self.live_display_token=0
        self.live_geometry_key=None
        self.live_geometry_token=0
        self.live_frame_cache=OrderedDict()
        self.live_component_cache=OrderedDict()
        self.live_partial_key=None
        self.live_partial_tiles={}
        self.live_strong_partial_cache=None
        self.live_strong_partial_after=None
        self.live_strong_partial_future=None
        self.live_strong_partial_token=0
        self.live_strong_partial_last=0.0
        self.live_strong_partial_displayed_rows=0
        self.canvas_title_ids={}
        self.live_anchor_cache=None
        self.live_fast_key=None;self.live_fast_tiles={};self.live_fast_display_token=0
        self.live_rendering_key=None
        self.scale_dragging=False
        self.live_settled_zero=False
        self.live_strong_build_token=None
        self.single_image=None;self.single_exact_key=None;self.single_exact_tile=None
        self.single_error_key=None;self.single_outside_key=None
        self.single_target_key=None;self.single_token=0;self.single_after=None;self.single_future=None
        self.single_fit_cache=None;self.single_local_cache=None;self.single_canvas_shape=None
        self.starless_source=None
        self.lazy_pairs=[]
        self.export_directory=None;self.workspaces=[];self.mapped_arrays=[]
        top=ttk.Frame(self,padding=8);top.pack(fill='x')
        self.global_log_button=install_log_access(self,top)
        if self.toolbox_mode:
            self.home_button=self.button(top,'返回工具箱','返回工具箱',self.close);self.home_button.pack(side='left',padx=(0,8))
        self.open_button=self.button(top,'打开照片','打开照片',self.open_image);self.open_button.pack(side='left')
        self.export_button=self.button(top,'导出缩星图','导出当前强度 · 16 位 TIFF',self.export);self.export_button.pack(side='left',padx=5)
        self.export_button.configure(state='disabled')
        self.fit_button=self.button(top,'适合窗口','适合窗口',self.fit);self.fit_button.pack(side='left',padx=5)
        self.actual_button=self.button(top,'1:1','原始像素',lambda:self.set_zoom(1));self.actual_button.pack(side='left')
        self.folder_button=self.button(top,'打开结果目录','打开结果目录',self.open_folder);self.folder_button.pack(side='right')
        self.settings_button=self.button(top,'软件设置','外部软件设置',self.settings);self.settings_button.pack(side='right',padx=6)
        body=ttk.Frame(self);body.pack(fill='both',expand=True)
        right=ttk.Frame(body,padding=16,width=260);right.pack(side='right',fill='y');right.pack_propagate(False)
        self.filename=ttk.Label(right,text='')
        self.filename.pack(fill='x',pady=(0,4))
        self.filename_full=''
        self.filename_popup=None
        self.filename.bind('<Enter>',self.show_filename_hint)
        self.filename.bind('<Leave>',self.hide_filename_hint)
        ttk.Label(right,text='缩星强度').pack(anchor='w')
        self.scale=ttk.Scale(right,from_=0,to=100,variable=self.amount,command=self.amount_changed)
        self.scale.pack(fill='x',pady=8)
        self.scale.bind('<ButtonPress-1>',self.strength_press,add='+')
        self.scale.bind('<ButtonRelease-1>',self.strength_release,add='+')
        self.bind_all('<ButtonRelease-1>',self.strength_release,add='+')
        self.scale.bind('<FocusOut>',self.strength_release,add='+')
        self.bind('<FocusOut>',lambda e:self.after_idle(
            lambda:self.strength_release() if self.focus_displayof() is None else None),add='+')
        self.value_label=ttk.Label(right,text='55%');self.value_label.pack(anchor='e')
        ttk.Label(right,text='查看画面').pack(anchor='w',pady=(10,0))
        self.view_combo=ttk.Combobox(right,textvariable=self.view,values=('三图对比','原图','本地方案','Siril','强去星'),state='readonly',width=13)
        self.view_combo.pack(fill='x',pady=(6,8));self.view_combo.bind('<<ComboboxSelected>>',self.view_changed)
        ttk.Label(right,text='导出算法').pack(anchor='w',pady=(10,0))
        self.mode_combo=ttk.Combobox(right,textvariable=self.mode,values=('同时计算','仅本地方案','仅 Siril','强去星'),state='readonly')
        self.mode_combo.pack(fill='x',pady=14)
        self.mode_combo.bind('<<ComboboxSelected>>',self.algorithm_changed)
        self.mode_hint=ttk.Label(right,text='',wraplength=220)
        actions=ttk.Frame(right);actions.pack(fill='x')
        self.run_button=self.button(actions,'开始缩星','生成缩星预览',self.run);self.run_button.configure(style='Primary.TButton');self.run_button.pack(fill='x',pady=(0,6))
        self.siril_button=self.button(actions,'在 Siril 打开','在 Siril 中打开工作副本',self.open_siril);self.siril_button.pack(fill='x')
        self.result_label=ttk.Label(right,text='',wraplength=220);self.result_label.pack(fill='x',pady=20)
        self.canvas=tk.Canvas(body,bg='#171717',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.empty_actions=tk.Frame(self.canvas,bg='#171717')
        self.empty_button=ttk.Button(self.empty_actions,text='打开一张照片',command=self.open_image)
        self.empty_button.pack(side='left',padx=6)
        self.empty_pair_button=ttk.Button(self.empty_actions,text='导入无星图和星点图',command=self.open_pair)
        self.empty_pair_button.pack(side='left',padx=6)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<MouseWheel>',self.wheel)
        self.canvas.bind('<Button-4>',lambda e:self.wheel(e,1.2))
        self.canvas.bind('<Button-5>',lambda e:self.wheel(e,1/1.2))
        self.canvas.bind('<ButtonPress-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<ButtonRelease-1>',lambda e:setattr(self,'drag',None))
        ttk.Label(self,textvariable=self.status,padding=8).pack(fill='x')
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.poll_after=self.after(100,self.poll)
        if session:
            self.after(150,lambda:self.load_session(Path(session)))

    def button(self,parent,text,hint,command):
        button=ttk.Button(parent,text=text,width=0,command=command)
        popup=[None]
        def show(event):
            hide()
            popup[0]=tk.Toplevel(self);popup[0].overrideredirect(True)
            ttk.Label(popup[0],text=hint,padding=7).pack()
            popup[0].geometry(f'+{button.winfo_rootx()}+{button.winfo_rooty()+button.winfo_height()+3}')
        def hide(event=None):
            if popup[0]:popup[0].destroy();popup[0]=None
        button.bind('<Enter>',show);button.bind('<Leave>',hide);button.bind('<Destroy>',hide)
        return button

    def show_filename(self,text):
        self.filename_full=text
        font=tkfont.Font(root=self,font=ttk.Style(self).lookup('TLabel','font') or 'TkDefaultFont')
        limit=200
        if font.measure(text)<=limit:
            shown=text
        else:
            suffix=text[-12:]
            while len(suffix)>4 and font.measure('…'+suffix)>limit:
                suffix=suffix[1:]
            prefix=text[:15]
            while prefix and font.measure(prefix+'…'+suffix)>limit:
                prefix=prefix[:-1]
            shown=prefix+'…'+suffix
        self.filename.configure(text=shown)

    def show_filename_hint(self,event=None):
        if not self.filename_full:return
        self.hide_filename_hint()
        self.filename_popup=tk.Toplevel(self)
        self.filename_popup.overrideredirect(True)
        ttk.Label(self.filename_popup,text=self.filename_full,padding=7).pack()
        self.filename_popup.geometry(f'+{self.filename.winfo_rootx()}+{self.filename.winfo_rooty()+self.filename.winfo_height()+3}')

    def hide_filename_hint(self,event=None):
        if self.filename_popup:
            self.filename_popup.destroy();self.filename_popup=None

    def pick(self,variable):
        path=filedialog.askopenfilename(parent=self)
        if path:variable.set(path)

    def settings(self):
        window=tk.Toplevel(self);window.title('外部软件设置');window.geometry('640x230')
        panel=ttk.Frame(window,padding=16);panel.pack(fill='both',expand=True)
        for label,variable in (('Siril 命令行程序',self.siril),('Siril 配置文件',self.config)):
            ttk.Label(panel,text=label).pack(anchor='w',pady=(8,0))
            row=ttk.Frame(panel);row.pack(fill='x',pady=6)
            ttk.Entry(row,textvariable=variable).pack(side='left',fill='x',expand=True)
            self.button(row,'…','选择文件',lambda v=variable:self.pick(v)).pack(side='right',padx=6)

    def algorithm_changed(self,event=None):
        self.scale_dragging=False
        self._clear_strong_partial()
        self.view.set({'仅 Siril':'Siril','仅本地方案':'本地方案','同时计算':'三图对比',
                       '强去星':'强去星'}[self.mode.get()])
        self.update_mode_hint()
        self.draw()

    def view_changed(self,event=None):
        self.scale_dragging=False
        self._clear_strong_partial()
        export_modes={'Siril':'仅 Siril','本地方案':'仅本地方案',
                      '三图对比':'同时计算','强去星':'强去星'}
        selected=self.view.get()
        if selected in export_modes:self.mode.set(export_modes[selected])
        self.update_mode_hint()
        self.draw()

    def update_mode_hint(self):
        if self.mode.get()=='强去星':
            self.mode_hint.configure(text='直接衰减星点信号；0% 为原图，100% 为所选无星图。效果依赖无星图。')
            if not self.mode_hint.winfo_manager():
                self.mode_hint.pack(fill='x',after=self.mode_combo,pady=(0,8))
        elif self.mode_hint.winfo_manager():
            self.mode_hint.pack_forget()

    def amount_changed(self,*args):
        self.value_label.configure(text=f'{self.amount.get():.0f}%')
        if self.amount.get()>0:self.live_settled_zero=False
        if self.live_pair is not None:
            if self.names()==('强去星',):
                if self.amount.get()==0:
                    self._clear_strong_partial(drop_raw=False)
                else:
                    self._schedule_strong_partial()
            if self.scale_dragging and self._large_siril_drag():
                amount=self.amount.get()/100
                supported=(self.live_anchor_cache is not None and
                           self.live_anchor_cache['domain'][0]<=amount<=
                           self.live_anchor_cache['domain'][1])
                stage='快速近似更新中' if supported else '松开后精确计算'
                self.result_label.configure(text=f'{self.amount.get():.0f}% {stage} · 未保存')
            else:
                self.result_label.configure(text=f'精确预览 {self.amount.get():.0f}% 计算中 · 未保存')
            self.draw()

    def strength_press(self,event=None):
        self.scale_dragging=True

    def strength_release(self,event=None):
        if not self.scale_dragging:return
        self.scale_dragging=False
        if self.live_pair is not None and self.live_key!=self.preview_key():
            if self.live_after is not None:
                self.after_cancel(self.live_after);self.live_after=None
            self.live_rendering_key=None
            self.render_live()

    def display_image(self,path,native_single=False):
        path=Path(path)
        if path.suffix.lower() in ('.tif','.tiff'):
            with tifffile.TiffFile(path) as tf:
                page=tf.pages[0]
                shape=page.shape
                profile_tag=page.tags.get(34675)
                profile=profile_tag.value if profile_tag else None
                large=len(shape)==3 and shape[-1] in (3,4) and shape[0]*shape[1]>=STREAM_DISPLAY_PIXELS
            if large:
                try:pixels=BoundedTiffArray(path)
                except (ValueError,TypeError):
                    with tifffile.TiffFile(path) as tf:pixels=tf.asarray(out='memmap')
                if (native_single and isinstance(pixels,BoundedTiffArray) and
                        pixels.ndim==3 and pixels.shape[-1]==3 and
                        pixels.dtype.kind=='u' and pixels.dtype.itemsize==2):
                    return LargeTiffImage(path,pixels,profile)
                maximum=np.iinfo(pixels.dtype).max if pixels.dtype.kind in 'ui' else 1
                workspace=tempfile.TemporaryDirectory(prefix='meteor-star-display-')
                self.workspaces.append(workspace)
                levels=stream_single_levels(NormalizedPreviewLevel(pixels,maximum),Path(workspace.name),
                    lambda level,done,total:self.events.put(('status',f'读取照片预览 {level} 层 {done*100//total}%')))
                for pair in levels:self.mapped_arrays.append(pair[0])
                return PyramidImage(levels,profile)
        array,profile=read_rgb(path)
        return self.display_array(array,profile)

    def display_array(self,array,profile=None):
        im=Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8))
        if profile:
            try:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile('sRGB'),outputMode='RGB')
            except (ValueError,OSError):pass
        return im

    def _cancel_single_preview(self,clear_image=False,clear_cache=False):
        self.single_token+=1
        if self.single_after is not None:
            self.after_cancel(self.single_after);self.single_after=None
        if self.single_future is not None:
            self.single_future.cancel();self.single_future=None
        self.single_target_key=None;self.single_exact_key=None;self.single_exact_tile=None
        self.single_error_key=None;self.single_outside_key=None
        if clear_image or clear_cache:
            self.single_fit_cache=None;self.single_local_cache=None
            self.single_canvas_shape=None
        if clear_image:self.single_image=None

    def _single_view_key(self):
        image=self.single_image
        if (image is None or self.live_pair is not None or
                self.images.get('原图') is not image or self.names()!=('原图',)):
            return None
        return (self.live_generation,id(image),self.zoom,self.center,
                self.canvas.winfo_width(),self.canvas.winfo_height())

    def _single_fit_key(self,key):
        image=self.single_image
        if image is None:return False
        zoom=min(max(1,key[4])/image.width,max(1,key[5]-30)/image.height)
        return key[3]==(image.width/2,image.height/2) and abs(key[2]-zoom)<1e-12

    def _schedule_single_preview(self,key):
        if key==self.single_target_key:return
        self._cancel_single_preview()
        self.single_target_key=key
        token=self.single_token
        self.single_after=self.after(60,lambda:self._start_single_preview(key,token))

    def _start_single_preview(self,key,token):
        self.single_after=None
        if token!=self.single_token or key!=self._single_view_key():return
        image=self.single_image
        zoom,center,pw,canvas_height=key[2:]
        ph=max(1,canvas_height-30)
        left,top=center[0]-pw/zoom/2,center[1]-ph/zoom/2
        x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
        x1,y1=min(image.width,int(np.ceil(left+pw/zoom))),min(image.height,int(np.ceil(top+ph/zoom)))
        if x1<=x0 or y1<=y0:
            self.single_outside_key=key
            self.status.set('当前视口在照片外')
            self.draw()
            return
        size=(max(1,round((x1-x0)*zoom)),max(1,round((y1-y0)*zoom)))
        placement=(round((x0-left)*zoom),30+round((y0-top)*zoom))
        events=self.events
        def cancelled():
            return (token!=self.single_token or key!=self.single_target_key or
                    image is not self.single_image)
        def work():
            try:
                image.validate()
                source=ViewportArray(image.source,x0,y0,x1,y1)
                rgb=render_reduced_viewport(source,ZeroViewport(source.shape),0,'strong',size,
                                            cancelled=cancelled)
                if rgb is None or cancelled():return
                image.validate()
                tile=Image.fromarray(rgb)
                if image.profile:
                    try:tile=ImageCms.profileToProfile(
                        tile,ImageCms.ImageCmsProfile(io.BytesIO(image.profile)),
                        ImageCms.createProfile('sRGB'),outputMode='RGB')
                    except (ValueError,OSError):pass
                if not cancelled():events.put(('single_live',key,token,tile,placement))
            except Exception:
                import traceback
                events.put(('single_error',key,token,traceback.format_exc()))
        self.single_future=self.live_pool.submit(work)

    def load_session(self,directory):
        self._cancel_single_preview(clear_image=True)
        self.scale_dragging=False
        self._clear_strong_partial()
        self.live_generation+=1;self.live_pair=None;self.live_tiles={};self.live_key=None
        self.live_anchor_cache=None;self.live_fast_key=None;self.live_fast_tiles={}
        self.session=directory
        meta=json.loads((directory/'input.json').read_text(encoding='utf-8'))
        self.source=Path(meta['source'])
        self.starless_source=Path(meta['starless_source']) if meta.get('starless_source') else None
        self.show_filename((
            f'无星图 {self.starless_source.name} · 星点图 {self.source.name}'
            if self.starless_source else self.source.name
        ))
        self.run_button.configure(state='disabled' if self.starless_source else 'normal')
        self.images={}
        lazy=meta.get('lazy_fits_pair_version') == LazyFitsPair.VERSION
        streamed=lazy or ((directory/'input.float32.npy').is_file() and (directory/'starless.float32.npy').is_file())
        if streamed:
            if lazy:
                pair=LazyFitsPair(self.source,self.starless_source,expected=meta['source_stamps'])
                self.lazy_pairs.append(pair)
                original,background=pair.original,pair.background
                levels=[(original,background),(pair.sampled_original(),None)]
            else:
                original=BoundedNpyArray(directory/'input.float32.npy')
                background=BoundedNpyArray(directory/'starless.float32.npy')
                levels=stream_preview_levels(original,background,directory)
            self.images['原图']=PyramidImage(levels)
            self.live_pair=(levels,None)
            for pair in levels:self.mapped_arrays.extend(pair)
            self.export_button.configure(state='normal')
        else:
            for label,name in (('原图','input.tif'),('本地方案','local-result.tif'),('Siril','siril-result.tif')):
                if (directory/name).is_file():self.images[label]=self.display_image(directory/name)
        comparison=directory/'comparison.json'
        if comparison.exists():
            data=json.loads(comparison.read_text(encoding='utf-8'))
            self.amount.set(data['amount']*100);self.amount_changed()
            self.amounts=data.get('method_amounts',{'本地方案':data['amount'],'Siril':data['amount']})
            self.result_label.configure(text=f"结果强度 {data['amount']*100:.0f}%\nSiril 参数 {data['siril_value']:.4f}")
        self.fit();self.status.set('已载入 · 所有视图同步缩放和平移')
        if not streamed and (directory/'starless.tif').is_file():
            generation=self.live_generation;events=self.events
            def warm():
                try:
                    original,profile=read_rgb(directory/'input.tif')
                    levels=preview_levels(original,read_rgb(directory/'starless.tif')[0])
                    events.put(('prepared',levels,profile,generation))
                except Exception:
                    import traceback
                    events.put(('live_error',traceback.format_exc()))
            self.live_pool.submit(warm)

    def open_image(self):
        if self.running:return
        path=filedialog.askopenfilename(parent=self,title='打开缩星照片',filetypes=[('照片','*.tif *.tiff *.png *.jpg *.jpeg')])
        if not path:return
        self.running=True
        for button in (self.open_button,self.empty_button,self.empty_pair_button,self.run_button):button.configure(state='disabled')
        self.status.set('正在读取照片…')
        def load():
            try:self.events.put(('loaded',Path(path),self.display_image(path,native_single=True)))
            except Exception as exc:
                import traceback
                self.events.put(('load_error',str(exc),traceback.format_exc()))
        threading.Thread(target=load,daemon=True).start()

    def open_pair(self):
        if self.running:return
        dialog=tk.Toplevel(self)
        self.pair_dialog=dialog
        dialog.title('导入无星图和星点图')
        dialog.resizable(False,False)
        dialog.transient(self)
        panel=ttk.Frame(dialog,padding=18);panel.pack(fill='both',expand=True)
        self.pair_paths={'starless':tk.StringVar(), 'stars':tk.StringVar()}
        self.pair_pick_buttons={}
        for key,label in (('starless','无星图'),('stars','星点图（Siril 蒙版）')):
            row=ttk.Frame(panel);row.pack(fill='x',pady=5)
            ttk.Label(row,text=label,width=19).pack(side='left')
            ttk.Entry(row,textvariable=self.pair_paths[key],width=46,state='readonly').pack(side='left',padx=(0,8))
            button=ttk.Button(row,text='选择…',command=lambda item=key:self.pick_pair_file(item))
            button.pack(side='left');self.pair_pick_buttons[key]=button
        self.pair_error=tk.StringVar(value='')
        ttk.Label(panel,textvariable=self.pair_error,foreground='#df8a8a').pack(anchor='w',pady=(4,0))
        actions=ttk.Frame(panel);actions.pack(anchor='e',pady=(8,0))
        ttk.Button(actions,text='取消',command=dialog.destroy).pack(side='left',padx=(0,8))
        self.pair_import_button=ttk.Button(actions,text='导入',command=self.import_pair,state='disabled')
        self.pair_import_button.pack(side='left')
        dialog.protocol('WM_DELETE_WINDOW',dialog.destroy)
        dialog.update_idletasks()
        dialog.grab_set()
        dialog.focus_force()

    def pick_pair_file(self,key):
        filters=[('星空图像','*.fit *.fits *.fts *.tif *.tiff *.png *.jpg *.jpeg')]
        label='无星图' if key=='starless' else '星点图（Siril 蒙版）'
        path=filedialog.askopenfilename(parent=self.pair_dialog,title=f'选择{label}',filetypes=filters)
        if path:self.pair_paths[key].set(path)
        self.pair_error.set('')
        self.pair_import_button.configure(state='normal' if all(value.get() for value in self.pair_paths.values()) else 'disabled')

    def import_pair(self):
        starless,stars=(self.pair_paths[key].get() for key in ('starless','stars'))
        if not starless or not stars:return
        if Path(stars).resolve()==Path(starless).resolve():
            self.pair_error.set('请选择两张不同的图像')
            return
        self.pair_dialog.destroy()
        self.start_pair_load(starless,stars)

    def start_pair_load(self,starless,stars):
        workspace=tempfile.TemporaryDirectory(prefix='meteor-star-pair-')
        self.workspaces.append(workspace)
        session=Path(workspace.name)
        siril,config=self.siril.get(),self.config.get()
        self.running=True
        for button in (self.open_button,self.empty_button,self.empty_pair_button,self.run_button,self.export_button):
            button.configure(state='disabled')
        self.status.set('正在读取星点图与无星图…')
        def load():
            try:
                engine=Comparison(stars,session,siril,config,starless_source=starless)
                original,background,profile=engine.prepare(lambda s:self.events.put(('status',s)))
                if engine.streamed:
                    pair=getattr(original,'pair',None)
                    if pair is not None:
                        sampled=pair.sampled_original(progress=lambda done,total:
                            self.events.put(('status',f'全幅原图占位 {done*100//total}%（{done}/{total} 行）')))
                        levels=[(original,background),(sampled,None)]
                    else:
                        def progress(level,kind,done,total):
                            self.events.put(('status',f'预览金字塔 {level} 层 · {kind} {done*100//total}%'))
                        levels=stream_preview_levels(original,background,session,progress)
                    image=PyramidImage(levels,profile)
                else:
                    levels=preview_levels(original,background)
                    image=self.display_array(original,profile)
                self.events.put(('pair_loaded',Path(stars),Path(starless),session,levels,profile,image))
            except Exception as exc:
                import traceback
                self.events.put(('pair_error',str(exc),traceback.format_exc()))
        threading.Thread(target=load,daemon=True).start()

    def run(self):
        if self.running or not self.images:return
        if self.starless_source is not None and self.live_pair is not None:
            self.amount_changed()
            return
        if not Path(self.siril.get()).is_file() or not Path(self.config.get()).is_file():
            self.status.set('请选择 Siril 命令行程序和已配置 StarNet 的 Siril 配置文件')
            self.settings();return
        self._cancel_single_preview()
        if self.session is None:
            workspace=tempfile.TemporaryDirectory(prefix='meteor-star-')
            self.workspaces.append(workspace);self.session=Path(workspace.name)
        self.running=True;self.run_button.configure(state='disabled');self.open_button.configure(state='disabled')
        self.empty_pair_button.configure(state='disabled')
        source,session,siril,config=self.source,self.session,self.siril.get(),self.config.get()
        amount=self.amount.get()/100;mode=self.mode.get()
        generation=self.live_generation
        def work():
            try:
                engine=Comparison(source,session,siril,config);self.engine=engine
                original,starless,profile=engine.prepare(lambda s:self.events.put(('status',s)))
                self.events.put(('prepared',preview_levels(original,starless),profile,generation))
                self.events.put(('ready',))
            except Exception as error:
                import traceback
                detail=traceback.format_exc()
                try:
                    session.mkdir(parents=True,exist_ok=True)
                    (session/'error.log').write_text(detail,encoding='utf-8')
                except OSError:pass
                self.events.put(('error',str(error),detail))
        threading.Thread(target=work,daemon=True).start()

    def export(self):
        if self.running or self.live_pair is None:return
        pair=self.live_pair
        original=pair[0][0][0]
        lazy_pair=getattr(original,'pair',None)
        if lazy_pair is not None:
            try:lazy_pair.validate()
            except ValueError as error:
                self.status.set(str(error));self.export_button.configure(state='disabled')
                append_runtime_log('缩星导出已停止',str(error))
                return
        if self.live_key!=self.preview_key():
            self.status.set('请等待当前强度的精确预览完成后再导出')
            return
        # Use the same backend decision for preflight and the export worker.
        # Paired lazy FITS and other large sources use the native tiled formula;
        # only the external PixelMath route needs Siril and its configuration.
        native_tiled_siril=(lazy_pair is not None or
                            (self.session/'input.float32.npy').is_file() or
                            original.nbytes>=512*1024*1024)
        if self.mode.get() in ('仅 Siril','同时计算') and not native_tiled_siril and (
            not Path(self.siril.get()).is_file() or not Path(self.config.get()).is_file()
        ):
            self.status.set('请先设置 Siril 命令行程序和配置文件')
            self.settings();return
        output=filedialog.asksaveasfilename(
            parent=self,title='命名缩星结果（自动放入独立时间戳文件夹）',
            initialfile=f'{self.source.stem}-缩星.tif',defaultextension='.tif',
            filetypes=[('16 位 TIFF','*.tif *.tiff')],confirmoverwrite=False,
        )
        if not output:return
        selected=Path(output)
        if selected.suffix.lower() not in ('.tif','.tiff') or not selected.stem.strip():
            self.status.set('请输入 TIFF 文件名（.tif 或 .tiff）')
            return
        from datetime import datetime
        destination=selected.parent/datetime.now().strftime('缩星_%Y%m%d_%H%M%S_%f')
        basename=selected.stem
        suffix=selected.suffix
        source,session,siril,config=self.source,self.session,self.siril.get(),self.config.get()
        starless_source=self.starless_source
        amount=self.amount.get()/100;mode=self.mode.get()
        self.running=True
        for button in (self.run_button,self.open_button,self.empty_pair_button,self.export_button):button.configure(state='disabled')
        self.status.set('正在导出 16 位 TIFF…')
        def work():
            created=False
            try:
                original,starless=pair[0][0];profile=pair[1]
                lazy_pair=getattr(original,'pair',None)
                if lazy_pair is not None:lazy_pair.validate()
                pipeline_export=(
                    isinstance(lazy_pair,LazyFitsPair) and
                    original.shape[0]*original.shape[1]>=EXPORT_PIPELINE_PIXELS and
                    psutil.virtual_memory().available>=1536*1048576)
                engine=Comparison(source,session,siril,config,starless_source=starless_source)
                destination.mkdir(parents=True,exist_ok=False)
                created=True
                both=mode=='同时计算'
                local_name=f'{basename}-本地{suffix}' if both else f'{basename}{suffix}'
                siril_name=f'{basename}-Siril{suffix}' if both else f'{basename}{suffix}'
                files=[];siril_backend=None
                if both and native_tiled_siril and pipeline_export:
                    self.events.put(('status','单次读取原像素，导出本地和 Siril 两种 16 位 TIFF'))
                    write_reduced_tiff_pair(
                        destination/local_name,destination/siril_name,original,starless,amount,
                        profile,lambda done,total:self.events.put((
                            'status',f'正在导出本地和 Siril 方案 {done*100//total}%（{done}/{total} 行）')))
                    files.extend((local_name,siril_name))
                    siril_backend='逐块等价公式'
                else:
                    if mode in ('仅本地方案','同时计算'):
                        write_reduced_tiff(destination/local_name,original,starless,amount,'local',profile,
                            lambda done,total:self.events.put(('status',f'导出本地方案 {done*100//total}%（{done}/{total} 行）')),
                            pipeline_reads=pipeline_export)
                        files.append(local_name)
                    if mode in ('仅 Siril','同时计算'):
                        # Siril PixelMath loads multiple full-size FITS images. Its memory
                        # demand exceeds practical limits on large mosaics (e.g. 23k×16k).
                        tiled=native_tiled_siril
                        if not tiled:
                            try:
                                engine.siril_reduce(amount,profile,lambda s:self.events.put(('status',s)))
                            except RuntimeError:
                                log=session/'siril-reduce.log'
                                if not log.is_file() or 'out of memory' not in log.read_text(encoding='utf-8',errors='replace').lower():
                                    raise
                                tiled=True
                        if tiled:
                            self.events.put(('status','使用内存安全的逐块 Siril 公式导出；保持原尺寸和 16 位精度'))
                            write_reduced_tiff(destination/siril_name,original,starless,amount,'siril',profile,
                                lambda done,total:self.events.put(('status',f'导出 Siril 方案 {done*100//total}%（{done}/{total} 行）')),
                                pipeline_reads=pipeline_export)
                            siril_backend='逐块等价公式'
                        else:
                            shutil.copyfile(session/'siril-result.tif',destination/siril_name)
                            siril_backend='Siril PixelMath'
                        files.append(siril_name)
                if mode=='强去星':
                    self.events.put(('status','逐块强去星导出；保持原尺寸和 16 位精度'))
                    write_reduced_tiff(destination/f'{basename}{suffix}',original,starless,amount,'strong',profile,
                        lambda done,total:self.events.put(('status',f'导出强去星 {done*100//total}%（{done}/{total} 行）')),
                        pipeline_reads=pipeline_export)
                    files.append(f'{basename}{suffix}')
                (destination/'comparison.json').write_text(json.dumps({
                    'source':str(source),
                    'starless_source':str(starless_source) if starless_source else None,
                    'amount':amount,'mode':mode,'siril_value':.5-.45*amount,
                    'files':files,'siril_backend':siril_backend,
                    'method':{'仅 Siril':'siril-dsa','仅本地方案':'local-screen',
                              '同时计算':'siril-and-local','强去星':'strong-positive-star-attenuation'}[mode],
                    'strong_formula':'B + max(O-B, 0) * (1-amount); amount=0 returns O; amount=1 returns B'
                        if mode=='强去星' else None,
                },ensure_ascii=False,indent=2),encoding='utf-8')
                self.events.put(('done',amount,mode,destination))
            except Exception as error:
                import traceback
                details=traceback.format_exc()
                if created:
                    try:shutil.rmtree(destination)
                    except OSError:details+='\n无法清除未完成的输出目录：'+str(destination)
                self.events.put(('error',str(error),details))
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        try:
            while True:
                event=self.events.get_nowait()
                if event[0]=='single_live':
                    key,token,tile,placement=event[1:]
                    if token==self.single_token and key==self._single_view_key():
                        try:self.single_image.validate()
                        except ValueError as error:
                            self._cancel_single_preview(clear_cache=True)
                            self.status.set(str(error));continue
                        self.single_exact_key=key
                        self.single_exact_tile=(tile,*placement)
                        if self._single_fit_key(key):
                            self.single_fit_cache=(key,self.single_exact_tile)
                        else:
                            self.single_local_cache=(key,self.single_exact_tile)
                        self.single_future=None
                        self.draw()
                        self.status.set('原图原像素精确视口已就绪')
                elif event[0]=='single_error':
                    key,token,detail=event[1:]
                    if token==self.single_token and key==self._single_view_key():
                        self.single_future=None
                        if '输入 TIFF 已变化' in detail:
                            self._cancel_single_preview(clear_cache=True)
                            self.status.set('输入 TIFF 已变化，请重新打开照片；现有画面已保留')
                        else:
                            self.single_error_key=key
                            self.status.set('原图精确视口读取失败，请查看运行日志')
                        append_runtime_log('原图精确视口读取失败',detail)
                elif event[0]=='live':
                    current=self.preview_key()
                    frame_key,tiles,token=event[1:4]
                    same_view=(frame_key[0]==current[0] and frame_key[2:]==current[2:])
                    intermediate=(same_view and current[7]=='强去星' and
                                  frame_key[1]>0 and current[1]>0 and
                                  token>self.live_display_token and self.live_key!=current)
                    exact=(frame_key==current and token>=self.live_display_token)
                    if exact or intermediate:
                        self.live_display_token=token
                        self.live_key,self.live_tiles=frame_key,tiles
                        if exact:
                            self.live_partial_key=None;self.live_partial_tiles={}
                            if frame_key[6]==('强去星',):self._clear_strong_partial()
                            self.live_fast_key=None;self.live_fast_tiles={}
                            self.live_rendering_key=None
                            if len(event)>4 and event[4] is not None and event[4]['geometry_key']==self.live_geometry_key:
                                self.live_anchor_cache=event[4]
                        self.live_frame_cache[frame_key]=tiles
                        self.live_frame_cache.move_to_end(frame_key)
                        while len(self.live_frame_cache)>6:self.live_frame_cache.popitem(last=False)
                        self.draw()
                        if exact:
                            if not self.running:self.export_button.configure(state='normal')
                            self.status.set(f'精确预览 {self.amount.get():.0f}% · 已完成')
                            self.result_label.configure(text=f'精确预览 {self.amount.get():.0f}% · 未保存')
                        else:
                            self.export_button.configure(state='disabled')
                            self.status.set(f'强去星画面 {frame_key[1]:.0f}% · 正在更新到 {self.amount.get():.0f}%')
                            self.result_label.configure(text=f'{frame_key[1]:.0f}% 旧预览 · 当前 {self.amount.get():.0f}% 计算中')
                elif event[0]=='live_fast':
                    frame_key,image,placement,token=event[1:]
                    current=self.preview_key()
                    same_view=(frame_key[0]==current[0] and frame_key[2:]==current[2:])
                    supported=(self.live_anchor_cache is not None and
                               self.live_anchor_cache['domain'][0]<=current[1]/100<=
                               self.live_anchor_cache['domain'][1])
                    accepted=(self.live_key!=current and token>self.live_fast_display_token and
                              supported and ((frame_key==current) or (self.scale_dragging and same_view)))
                    if accepted:
                        self.live_fast_display_token=token
                        self.live_fast_key=frame_key
                        self.live_fast_tiles={'Siril':(image,*placement)}
                        self.draw()
                        self.export_button.configure(state='disabled')
                        if frame_key==current:
                            stage=('松开后计算原像素精确预览' if self.scale_dragging else
                                   '原像素精确预览计算中')
                            self.status.set(f'快速预览（近似）{frame_key[1]:.0f}% · {stage}')
                        else:
                            self.status.set(f'快速预览（近似）{frame_key[1]:.0f}% · 目标 {current[1]:.0f}%')
                        self.result_label.configure(text=f'快速预览（近似）{frame_key[1]:.0f}% · 未保存')
                elif event[0]=='live_fast_error':
                    if event[1]==self.preview_key():
                        append_runtime_log('快速预览失败；精确预览继续',event[2])
                elif event[0]=='live_partial':
                    frame_key,name,begin,end,band,tx,ty,token=event[1:]
                    if frame_key==self.preview_key() and token==self.live_token and self.live_key!=frame_key:
                        if self.live_partial_key!=frame_key:
                            self.live_partial_key=frame_key;self.live_partial_tiles={}
                        self.live_partial_tiles.setdefault(name,[]).append((band,tx,ty))
                        photo=ImageTk.PhotoImage(band);self.handles.append(photo)
                        self.canvas.create_image(tx,ty,image=photo,anchor='nw')
                        title_id=self.canvas_title_ids.get(name)
                        if title_id is not None:
                            rest=('余区快速近似' if self.live_fast_key==frame_key else
                                  '整幅更新中')
                            self.canvas.itemconfigure(title_id,text=(
                                f'{name} · {self.amount.get():.0f}%（原像素精确分段，{rest}）'))
                        self.export_button.configure(state='disabled')
                        self.status.set(f'精确预览 {name} {self.amount.get():.0f}% · 已显示原像素计算区域，整幅仍在计算')
                elif event[0]=='strong_component_partial':
                    geometry_key,component_key,begin,end,components,tx,ty,build_token=event[1:]
                    if (geometry_key==self.live_geometry_key and
                            component_key[0]==self.live_generation and
                            build_token==self.live_strong_build_token and
                            not self.live_settled_zero and
                            self.names()==('强去星',)):
                        cache=self.live_strong_partial_cache
                        if cache is None or cache['component_key']!=component_key:
                            if begin!=0:continue
                            cache={'geometry_key':geometry_key,'component_key':component_key,
                                   'placement':(tx,ty),'bands':[]}
                            self.live_strong_partial_cache=cache
                        if begin==(cache['bands'][-1][1] if cache['bands'] else 0):
                            cache['bands'].append((begin,end,components))
                            self._schedule_strong_partial()
                elif event[0]=='strong_partial_image':
                    frame_key,geometry_key,component_key,image,tx,ty,begin,completed,ticket=event[1:]
                    cache=self.live_strong_partial_cache
                    if (ticket==self.live_strong_partial_token and
                            frame_key==self.preview_key() and self.live_key!=frame_key and
                            self.names()==('强去星',) and self.amount.get()>0 and
                            geometry_key==self.live_geometry_key and cache is not None and
                            cache['component_key']==component_key):
                        lazy_pair=getattr(self.live_pair[0][0][0],'pair',None)
                        if lazy_pair is not None:
                            try:lazy_pair.validate()
                            except ValueError as error:
                                self._clear_strong_partial()
                                self.status.set(str(error))
                                self.export_button.configure(state='disabled')
                                continue
                        if (self.live_partial_key!=frame_key or
                                '强去星' not in self.live_partial_tiles):
                            self.canvas.delete('strong-partial')
                            self.live_partial_key=frame_key
                            self.live_partial_tiles={'强去星':[]}
                            self.live_strong_partial_displayed_rows=0
                        if begin!=self.live_strong_partial_displayed_rows:
                            self._schedule_strong_partial()
                            continue
                        photo=ImageTk.PhotoImage(image)
                        self.handles.append(photo)
                        self.canvas.create_image(tx,ty+begin,image=photo,anchor='nw',
                                                 tags='strong-partial')
                        self.live_partial_tiles['强去星'].append((image,tx,ty+begin))
                        self.live_strong_partial_displayed_rows=completed
                        title_id=self.canvas_title_ids.get('强去星')
                        if title_id is not None:
                            self.canvas.itemconfigure(title_id,text=(
                                f'强去星 · {self.amount.get():.0f}%（原像素精确分段，整幅更新中）'))
                        self.export_button.configure(state='disabled')
                        self.status.set(f'强去星 {self.amount.get():.0f}% · 原像素精确分段 '
                                        f'{completed}/{component_key[-1][1]} 行，整幅更新中')
                elif event[0]=='strong_partial_error':
                    if event[1]==self.preview_key():
                        append_runtime_log('强去星精确分段显示失败；整幅精确预览继续',event[2])
                elif event[0]=='live_progress':
                    if (event[1]==self.preview_key() and event[5]==self.live_token and
                            self.live_key!=event[1]):
                        self.status.set(f'精确预览 {event[2]} {self.amount.get():.0f}% · {event[3]*100//event[4]}%（{event[3]}/{event[4]} 行）')
                elif event[0]=='strong_components_progress':
                    if (event[1]==self.live_geometry_key and self.mode.get()=='强去星' and
                            self.amount.get()>0 and not self.running and
                            event[4]==self.live_strong_build_token and
                            event[5] not in self.live_component_cache and
                            self.live_key!=self.preview_key()):
                        self.status.set(f'强去星原像素视口缓存 · {event[2]*100//event[3]}%'
                                        f'（{event[2]}/{event[3]} 行）· 目标 {self.amount.get():.0f}%')
                elif event[0]=='live_error':
                    if (event[1]==self.preview_key() and event[3]==self.live_token and
                            self.live_key!=event[1]):
                        self.live_rendering_key=None
                        append_runtime_log('缩星预览失败',event[2])
                        if '输入 FITS 已变化' in event[2]:
                            self.status.set('输入 FITS 已变化，请重新导入；现有画面已保留')
                        else:
                            self.status.set('预览失败，请查看运行日志')
                elif event[0]=='prepared':
                    if event[3]!=self.live_generation:continue
                    self._cancel_single_preview(clear_image=True)
                    self.live_pair=(event[1],event[2]);self.live_key=None
                    self.export_button.configure(state='disabled')
                    self.algorithm_changed()
                    self.draw()
                elif event[0]=='pair_loaded':
                    self._cancel_single_preview(clear_image=True)
                    self.running=False
                    self._clear_strong_partial()
                    self.source,self.starless_source,self.session=event[1:4]
                    self.export_directory=None;self.error_details=''
                    self.images={'原图':event[6]};self.amounts={}
                    self.live_generation+=1;self.live_pair=(event[4],event[5])
                    lazy_pair=getattr(event[4][0][0],'pair',None)
                    if lazy_pair is not None:self.lazy_pairs.append(lazy_pair)
                    for pair in event[4]:self.mapped_arrays.extend(pair)
                    self.live_key=None;self.live_tiles={}
                    self.scale_dragging=False
                    self.live_anchor_cache=None;self.live_fast_key=None;self.live_fast_tiles={}
                    self.show_filename(f'无星图 {self.starless_source.name} · 星点图 {self.source.name}')
                    for button in (self.open_button,self.empty_button,self.empty_pair_button):
                        button.configure(state='normal')
                    self.run_button.configure(state='disabled')
                    self.export_button.configure(state='disabled')
                    self.algorithm_changed();self.fit()
                    self.status.set('星点图与无星图已载入')
                elif event[0]=='pair_error':
                    self.running=False
                    for button in (self.open_button,self.empty_button,self.empty_pair_button):
                        button.configure(state='normal')
                    self.run_button.configure(state='disabled' if self.starless_source or not self.images else 'normal')
                    self.export_button.configure(state='normal' if self.live_pair is not None and self.live_key==self.preview_key() else 'disabled')
                    self.error_details=event[2]
                    self.status.set('导入失败：'+event[1]);self.show_log()
                elif event[0] in ('loaded','load_error'):
                    self.running=False
                    for button in (self.open_button,self.empty_button,self.empty_pair_button,self.run_button):button.configure(state='normal')
                    if event[0]=='loaded':
                        self._cancel_single_preview(clear_image=True)
                        self._clear_strong_partial()
                        self.source=event[1]
                        self.starless_source=None
                        self.session=None;self.export_directory=None
                        self.export_button.configure(state='disabled')
                        self.view.set('原图')
                        self.images={'原图':event[2]};self.amounts={};self.error_details=''
                        self.single_image=event[2] if isinstance(event[2],LargeTiffImage) else None
                        self.live_generation+=1;self.live_pair=None;self.live_tiles={};self.live_key=None
                        self.scale_dragging=False
                        self.live_anchor_cache=None;self.live_fast_key=None;self.live_fast_tiles={}
                        self.run_button.configure(text='开始缩星')
                        self.show_filename(self.source.name);self.result_label.configure(text='')
                        self.fit();self.status.set(
                            '原图抽样占位 · 原像素精确视口计算中' if self.single_image is not None
                            else '已打开照片')
                    else:
                        self.error_details=event[2];self.status.set('打开失败：'+event[1]);self.show_log()
                elif event[0]=='status':
                    self.status.set(event[1][-180:]);append_runtime_log('缩星 · '+event[1])
                elif event[0]=='image':
                    self.images[event[1]]=self.display_image(event[2]);self.amounts[event[1]]=event[3];self.draw()
                elif event[0] in ('ready','done','error'):
                    self.running=False
                    self.run_button.configure(state='disabled' if self.starless_source else 'normal')
                    self.open_button.configure(state='normal');self.empty_pair_button.configure(state='normal')
                    self.export_button.configure(state='normal' if self.live_pair is not None and self.live_key==self.preview_key() else 'disabled')
                    if event[0]=='ready':
                        self.status.set('预览已就绪');self.amount_changed()
                    elif event[0]=='error':
                        self.error_details=event[2];self.status.set(event[1]);self.show_log()
                    else:
                        self.export_directory=event[3]
                        self.result_label.configure(text=f'已保存 · {event[1]*100:.0f}%')
                        self.status.set('处理完成 · 结果已保存为 16 位 TIFF')
                        append_runtime_log(f'缩星保存完成 · {self.export_directory} · {event[2]} · {event[1]*100:.0f}%')
                        if abs(event[1]*100-self.amount.get())>.01:self.amount_changed()
        except queue.Empty:pass
        self.poll_after=self.after(100,self.poll)

    def names(self):
        return ('原图','本地方案','Siril') if self.view.get()=='三图对比' else (self.view.get(),)

    def preview_key(self):
        return (self.live_generation,round(self.amount.get(),6),self.zoom,self.center,self.canvas.winfo_width(),self.canvas.winfo_height(),self.names(),self.mode.get())

    def schedule_live(self):
        if self.live_after is None:
            self.live_after=self.after(60,self.render_live)

    def _siril_middle_frame(self,key):
        """Reuse an already exact interior-strength view at this geometry."""
        frames=list(reversed(self.live_frame_cache.items()))
        for low,high in ((.54,.56),(.05,.95)):
            for old_key,tiles in frames:
                if (old_key[0]==key[0] and old_key[2:]==key[2:] and
                        low<=old_key[1]/100<=high and 'Siril' in tiles):
                    return old_key[1]/100,tiles['Siril'][0]
        return None

    def _large_siril_drag(self,names=None):
        if self.live_pair is None or (names or self.names())!=('Siril',) or self.zoom>=1:
            return False
        original=self.live_pair[0][0][0]
        if getattr(original,'pair',None) is None:return False
        h,w=original.shape[:2]
        pw=max(1,self.canvas.winfo_width());ph=max(1,self.canvas.winfo_height()-30)
        left,top=self.center[0]-pw/self.zoom/2,self.center[1]-ph/self.zoom/2
        x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
        x1,y1=min(w,int(np.ceil(left+pw/self.zoom))),min(h,int(np.ceil(top+ph/self.zoom)))
        return max(0,x1-x0)*max(0,y1-y0)>=STREAM_DISPLAY_PIXELS

    def _strong_component_key(self,pair,zoom,center,pw,ph,generation):
        """Compute the positive-cache identity without reading source pixels."""
        if zoom>=1:return None
        original=pair[0][0][0];h,w=original.shape[:2]
        left,top=center[0]-pw/zoom/2,center[1]-ph/zoom/2
        x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
        x1,y1=min(w,int(np.ceil(left+pw/zoom))),min(h,int(np.ceil(top+ph/zoom)))
        if x1<=x0 or y1<=y0:return None
        size=(max(1,round((x1-x0)*zoom)),max(1,round((y1-y0)*zoom)))
        if size[0]>=x1-x0 and size[1]>=y1-y0:return None
        return generation,x0,y0,x1,y1,size

    def _clear_strong_partial(self,drop_raw=True):
        if self.live_strong_partial_after is not None:
            self.after_cancel(self.live_strong_partial_after)
            self.live_strong_partial_after=None
        if self.live_strong_partial_future is not None:
            self.live_strong_partial_future.cancel()
        self.live_strong_partial_token+=1
        if drop_raw:self.live_strong_partial_cache=None
        self.live_strong_partial_displayed_rows=0
        self.canvas.delete('strong-partial')
        if self.live_partial_key is not None and self.live_partial_key[6]==('强去星',):
            self.live_partial_key=None;self.live_partial_tiles={}

    def _schedule_strong_partial(self):
        cache=self.live_strong_partial_cache
        if (cache is None or not cache['bands'] or self.live_pair is None or
                self.names()!=('强去星',) or self.amount.get()<=0 or
                cache['geometry_key']!=self.live_geometry_key or
                self.live_key==self.preview_key()):
            return
        if self.live_strong_partial_after is None:
            elapsed=time.monotonic()-self.live_strong_partial_last
            delay=max(0,round((.13-elapsed)*1000))
            self.live_strong_partial_after=self.after(delay,self._render_strong_partial)

    def _render_strong_partial(self):
        self.live_strong_partial_after=None
        cache=self.live_strong_partial_cache
        if (cache is None or not cache['bands'] or self.live_pair is None or
                self.names()!=('强去星',) or self.amount.get()<=0 or
                cache['geometry_key']!=self.live_geometry_key):
            return
        key=self.preview_key()
        if self.live_key==key:return
        self.live_strong_partial_token+=1
        ticket=self.live_strong_partial_token
        bands=tuple(cache['bands'])
        begin=(self.live_strong_partial_displayed_rows
               if self.live_partial_key==key else 0)
        selected=tuple(band for band in bands if band[1]>begin)
        if not selected:return
        if selected[0][0]!=begin:
            begin=0;selected=bands
        component_key=cache['component_key']
        tx,ty=cache['placement']
        geometry_key=cache['geometry_key']
        amount=key[1]/100
        profile=self.live_pair[1]
        events=self.events
        if self.live_strong_partial_future is not None:
            self.live_strong_partial_future.cancel()
        def work():
            try:
                rgb=[]
                for start,end,components in selected:
                    if ticket!=self.live_strong_partial_token:return
                    rgb.append(blend_strong_components(
                        (None,components[:,:,:3],components[:,:,3:]),amount))
                if ticket!=self.live_strong_partial_token:return
                image=Image.fromarray(np.concatenate(rgb,axis=0))
                if profile:
                    try:image=ImageCms.profileToProfile(
                        image,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                        ImageCms.createProfile('sRGB'),outputMode='RGB')
                    except (ValueError,OSError):pass
                events.put(('strong_partial_image',key,geometry_key,component_key,
                            image,tx,ty,begin,selected[-1][1],ticket))
            except Exception:
                import traceback
                events.put(('strong_partial_error',key,traceback.format_exc(),ticket))
        self.live_strong_partial_last=time.monotonic()
        self.live_strong_partial_future=self.live_fast_pool.submit(work)

    def render_live(self):
        self.live_after=None
        if self.live_pair is None:return
        key=self.preview_key();pair=self.live_pair;names=self.names()
        self.live_token+=1;token=self.live_token
        zoom,center=self.zoom,self.center
        pw=max(1,self.canvas.winfo_width()//len(names));ph=max(1,self.canvas.winfo_height()-30)
        amount=self.amount.get()/100;events=self.events
        self.live_settled_zero=(names==('强去星',) and amount==0 and
                                not self.scale_dragging)
        if self.live_settled_zero:
            self.live_strong_build_token=None
            self._clear_strong_partial()
        geometry_key=(key[0],zoom,center,pw,ph,names)
        if geometry_key!=self.live_geometry_key:
            self.live_geometry_key=geometry_key
            self.live_geometry_token+=1
            self.live_strong_build_token=None
            self._clear_strong_partial()
            # Switching between single-view algorithms keeps one Siril curve
            # for the same source and physical viewport. The visible near
            # frame is always cleared immediately on a mode change.
            if (self.live_anchor_cache is not None and
                    self.live_anchor_cache['geometry_key'][:5]!=geometry_key[:5]):
                self.live_anchor_cache=None
            self.live_fast_key=None;self.live_fast_tiles={}
        geometry_token=self.live_geometry_token
        if self.live_future is not None:self.live_future.cancel()
        if self.live_fast_future is not None:self.live_fast_future.cancel()
        if self.live_key==key or key in self.live_frame_cache:
            # A displayed exact frame remains authoritative even after its
            # separate LRU entry was evicted. Delayed slider callbacks must
            # not start the same render again or reset its ready status.
            lazy_pair=getattr(pair[0][0][0],'pair',None)
            if lazy_pair is not None:
                try:lazy_pair.validate()
                except ValueError as error:
                    self.status.set(str(error))
                    self.export_button.configure(state='disabled')
                    self.live_rendering_key=None
                    return
        if self.live_key==key:
            if names==('强去星',):self._clear_strong_partial(drop_raw=False)
            self.live_display_token=token
            self.live_rendering_key=None
            self.live_partial_key=None;self.live_partial_tiles={}
            self.live_fast_key=None;self.live_fast_tiles={}
            if not self.running:
                self.export_button.configure(state='normal')
                if self.status.get().startswith(('精确预览','快速预览','强去星画面',
                                                 '强去星原像素视口缓存','强度 ','预览失败')):
                    self.status.set(f'精确预览 {self.amount.get():.0f}% · 已就绪')
                if '计算中' in self.result_label.cget('text'):
                    self.result_label.configure(text=f'精确预览 {self.amount.get():.0f}% · 未保存')
            return
        if key in self.live_frame_cache:
            if names==('强去星',):self._clear_strong_partial(drop_raw=False)
            self.live_frame_cache.move_to_end(key)
            self.live_key,self.live_tiles=key,self.live_frame_cache[key]
            self.live_display_token=token
            self.draw()
            if not self.running:
                self.export_button.configure(state='normal')
                if self.status.get().startswith(('精确预览','快速预览','强去星画面',
                                                 '强去星原像素视口缓存','强度 ','预览失败')):
                    self.status.set(f'精确预览 {self.amount.get():.0f}% · 已就绪')
                if '计算中' in self.result_label.cget('text'):
                    self.result_label.configure(text=f'精确预览 {self.amount.get():.0f}% · 未保存')
            self.live_rendering_key=None
            return
        anchor_cache=(self.live_anchor_cache if self.live_anchor_cache is not None and
                      self.live_anchor_cache['geometry_key']==geometry_key and names==('Siril',) and
                      self.live_anchor_cache['domain'][0]<=amount<=self.live_anchor_cache['domain'][1]
                      else None)
        self.live_rendering_key=key
        if anchor_cache is not None:
            prepared=anchor_cache['prepared']
            placement=anchor_cache['placement']
            def quick_work():
                try:
                    pixels=blend_siril_preview_curve(prepared,amount)
                    events.put(('live_fast',key,Image.fromarray(pixels),placement,token))
                except Exception:
                    import traceback
                    events.put(('live_fast_error',key,traceback.format_exc(),token))
            self.live_fast_future=self.live_fast_pool.submit(quick_work)
            if self.scale_dragging:
                self.status.set(f'快速预览 {amount*100:.0f}% · 近似画面更新中，松开后精确计算')
                return
        elif self.scale_dragging and self._large_siril_drag(names):
            self.status.set(f'强度 {amount*100:.0f}% · 松开后计算原像素精确预览')
            return
        prior_middle=self._siril_middle_frame(key) if names==('Siril',) else None
        prior_exact=any(old_key[0]==key[0] and old_key[2:]==key[2:] and
                        'Siril' in tiles for old_key,tiles in self.live_frame_cache.items())
        strong_key=(self._strong_component_key(pair,zoom,center,pw,ph,key[0])
                    if names==('强去星',) and amount>0 else None)
        if strong_key is not None and strong_key not in self.live_component_cache:
            self.status.set(f'强去星原像素视口缓存计算中 · 目标 {amount*100:.0f}%')
        elif strong_key is not None:
            self.status.set(f'强去星视口缓存合成中 · 目标 {amount*100:.0f}%')
        else:
            self.status.set(f'精确预览 {amount*100:.0f}% · 0%')
        self.live_partial_key=key;self.live_partial_tiles={}
        if names==('强去星',) and amount>0:self._schedule_strong_partial()
        def work():
            try:
                levels,profile=pair
                # Every output viewport pixel starts from the native float32
                # image. Applying nonlinear DSA to pyramid pixels first made
                # fit-to-window previews much stronger than the saved TIFF.
                original,background=levels[0];h,w=original.shape[:2]
                lazy_pair=getattr(original,'pair',None)
                if lazy_pair is not None:lazy_pair.validate()
                left,top=center[0]-pw/zoom/2,center[1]-ph/zoom/2
                x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
                x1,y1=min(w,int(np.ceil(left+pw/zoom))),min(h,int(np.ceil(top+ph/zoom)))
                tiles={}
                anchor_payload=None
                if x1>x0 and y1>y0:
                    size=(max(1,round((x1-x0)*zoom)),max(1,round((y1-y0)*zoom)))
                    large_roi=(lazy_pair is not None and zoom<1 and
                               (x1-x0)*(y1-y0)>=STREAM_DISPLAY_PIXELS)
                    available=psutil.virtual_memory().available if large_roi else 0
                    pipeline_reads=large_roi and available>=MIN_PIPELINE_AVAILABLE
                    pipeline_max_rows=(32 if available<1536*1024*1024 else
                                       48 if available<3*1024*1024*1024 else None)
                    if large_roi:
                        append_runtime_log(
                            f"缩星精确预览读取 · {'双源有界流水' if pipeline_reads else '低内存顺序读取'} · "
                            f"可用物理内存 {available//1048576} MiB · "
                            f"条带上限 {pipeline_max_rows or '默认'} 行")
                    prepare_outer=(
                        self.live_anchor_cache is None and prior_exact and names==('Siril',) and
                        lazy_pair is not None and profile is None and large_roi and
                        x0==0 and y0==0 and x1==w and y1==h and
                        size[0]*size[1]<=3_000_000 and available>=1536*1048576 and
                        (prior_middle is not None or .05<=amount<=.95)
                    )
                    shared_compare=(names==('原图','本地方案','Siril') and large_roi and
                                    pipeline_reads and
                                    (size[0]<x1-x0 or size[1]<y1-y0))
                    for name in names:
                        if name=='原图':
                            source_image=self.images.get('原图')
                            if source_image is not None:
                                source_box=(x0,y0,x1,y1)
                                source_sample=(Image.Resampling.NEAREST if abs(zoom-1)<1e-9
                                               else Image.Resampling.BILINEAR)
                                image=source_image.resize(size,source_sample,source_box)
                                tiles[name]=(image,round((x0-left)*zoom),30+round((y0-top)*zoom),
                                             (x0,y0,x1,y1))
                            continue
                        if name in tiles:
                            continue
                        if name=='本地方案' and shared_compare:
                            if (key[0]!=self.live_generation or
                                    geometry_token!=self.live_geometry_token or
                                    token!=self.live_token):
                                return
                            original_roi=ViewportArray(original,x0,y0,x1,y1)
                            background_roi=ViewportArray(background,x0,y0,x1,y1)
                            previous_percent=-1
                            def shared_progress(done,total):
                                nonlocal previous_percent
                                percent=done*100//total
                                if percent>=previous_percent+5 or done==total:
                                    previous_percent=percent
                                    events.put(('live_progress',key,'本地和 Siril',done,total,token))
                            def shared_partial(result_name,begin,end,pixels):
                                band=Image.fromarray(pixels)
                                if profile:
                                    try:
                                        band=ImageCms.profileToProfile(
                                            band,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile('sRGB'),outputMode='RGB')
                                    except (ValueError,OSError):
                                        pass
                                tx=names.index(result_name)*pw+round((x0-left)*zoom)
                                ty=30+round((y0-top)*zoom)+begin
                                events.put(('live_partial',key,result_name,begin,end,band,tx,ty,token))
                            rgb_pair=render_reduced_viewport_pair(
                                original_roi,background_roi,amount,size,
                                progress=shared_progress,
                                cancelled=lambda:(key[0]!=self.live_generation or
                                                  geometry_token!=self.live_geometry_token or
                                                  token!=self.live_token),
                                pipeline_reads=True,pipeline_max_rows=pipeline_max_rows,
                                siril_partial=lambda begin,end,pixels:
                                    shared_partial('Siril',begin,end,pixels),
                                local_partial=lambda begin,end,pixels:
                                    shared_partial('本地方案',begin,end,pixels))
                            if rgb_pair is None:
                                return
                            if lazy_pair is not None:
                                lazy_pair.validate()
                            for result_name,method_name in (('本地方案','local'),('Siril','siril')):
                                image=Image.fromarray(rgb_pair[method_name])
                                if profile:
                                    try:
                                        image=ImageCms.profileToProfile(
                                            image,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile('sRGB'),outputMode='RGB')
                                    except (ValueError,OSError):
                                        pass
                                tiles[result_name]=(image,
                                    round((x0-left)*zoom),
                                    30+round((y0-top)*zoom),(x0,y0,x1,y1))
                            continue
                        method={'Siril':'siril','本地方案':'local','强去星':'strong'}[name]
                        if (key[0]!=self.live_generation or geometry_token!=self.live_geometry_token or
                                (method!='strong' or amount==0) and token!=self.live_token):
                            return
                        previous_percent=-1
                        def progress(done,total):
                            nonlocal previous_percent
                            percent=done*100//total
                            if percent>=previous_percent+5 or done==total:
                                previous_percent=percent
                                events.put(('live_progress',key,name,done,total,token))
                        original_roi=ViewportArray(original,x0,y0,x1,y1)
                        background_roi=ViewportArray(background,x0,y0,x1,y1)
                        component_key=(key[0],x0,y0,x1,y1,size)
                        components=(self.live_component_cache.get(component_key)
                                    if method=='strong' and amount>0 else None)
                        if (method=='strong' and amount>0 and zoom<1 and
                                (size[0]<x1-x0 or size[1]<y1-y0) and components is None):
                            self.live_strong_build_token=token
                            def component_progress(done,total):
                                if done==total or done==1 or done*100//total != (done-1)*100//total:
                                    events.put(('strong_components_progress',geometry_key,done,total,
                                                token,component_key))
                            def component_partial(begin,end,pixels):
                                tx=round((x0-left)*zoom)
                                ty=30+round((y0-top)*zoom)+begin
                                events.put(('strong_component_partial',geometry_key,component_key,
                                            begin,end,pixels,tx,ty,token))
                            components=render_strong_components(
                                original_roi,background_roi,size,progress=component_progress,
                                cancelled=lambda:(geometry_token!=self.live_geometry_token or
                                    key[0]!=self.live_generation or
                                    (self.live_settled_zero and token!=self.live_token)),
                                pipeline_reads=pipeline_reads,pipeline_max_rows=pipeline_max_rows,
                                include_original=False,
                                partial=(component_partial if size[0]*size[1]<=3_000_000 and
                                         (not large_roi or available>=1536*1048576) else None))
                            if components is None:return
                            self.live_component_cache[component_key]=components
                            self.live_component_cache.move_to_end(component_key)
                            while len(self.live_component_cache)>2:self.live_component_cache.popitem(last=False)
                        outer=None
                        if components is not None:
                            rgb=blend_strong_components(components,amount)
                            progress(y1-y0,y1-y0)
                        else:
                            def partial(begin,end,pixels):
                                band=Image.fromarray(pixels)
                                if profile:
                                    try:band=ImageCms.profileToProfile(
                                        band,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                        ImageCms.createProfile('sRGB'),outputMode='RGB')
                                    except (ValueError,OSError):pass
                                tx=names.index(name)*pw+round((x0-left)*zoom)
                                ty=30+round((y0-top)*zoom)+begin
                                events.put(('live_partial',key,name,begin,end,band,tx,ty,token))
                            outer={} if prepare_outer and method=='siril' else None
                            rgb=render_reduced_viewport(
                                original_roi,background_roi,amount,method,size,
                                progress=progress,cancelled=lambda:(key[0]!=self.live_generation or
                                    geometry_token!=self.live_geometry_token or
                                    ((method!='strong' or amount==0) and token!=self.live_token)),
                                pipeline_reads=pipeline_reads,pipeline_max_rows=pipeline_max_rows,
                                partial=partial if method=='siril' and large_roi else None,
                                outer_anchors_out=outer)
                        if rgb is None:return
                        if outer is not None and 'zero' in outer:
                            try:
                                base,middle=(prior_middle if prior_middle is not None else
                                             (amount,Image.fromarray(rgb)))
                                prepared=prepare_siril_preview_curve(
                                    outer['zero'],np.asarray(middle,dtype=np.float32)/255,
                                    outer['full'],base)
                                # Only the default 55% middle anchor has
                                # full-span real-star validation. Other middle
                                # strengths serve nearby adjustments only.
                                domain=((0.,1.) if .54<=base<=.56 else
                                        (max(0.,base-.1),min(1.,base+.1)))
                                placement=(round((x0-left)*zoom),30+round((y0-top)*zoom),
                                           (x0,y0,x1,y1))
                                anchor_payload={'geometry_key':geometry_key,'prepared':prepared,
                                                'placement':placement,'domain':domain}
                            except Exception:
                                import traceback
                                append_runtime_log('快速预览锚点准备失败；精确预览仍可用',traceback.format_exc())
                        image=Image.fromarray(rgb)
                        if profile:
                            try:image=ImageCms.profileToProfile(image,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile('sRGB'),outputMode='RGB')
                            except (ValueError,OSError):pass
                        tiles[name]=(image,round((x0-left)*zoom),30+round((y0-top)*zoom),
                                     (x0,y0,x1,y1))
                if key[0]!=self.live_generation or geometry_token!=self.live_geometry_token:return
                if (names!=('强去星',) or amount==0) and token!=self.live_token:return
                events.put(('live',key,tiles,token,anchor_payload))
            except Exception:
                import traceback
                events.put(('live_error',key,traceback.format_exc(),token))
        self.live_future=self.live_pool.submit(work)

    def fit(self):
        if not self.images:return
        w,h=next(iter(self.images.values())).size
        self.center=(w/2,h/2)
        self.zoom=min(max(1,self.canvas.winfo_width()//len(self.names()))/w,max(1,self.canvas.winfo_height()-30)/h)
        self.draw()

    def set_zoom(self,value):self.zoom=value;self.draw()

    def wheel(self,event,factor=None):
        self.zoom=max(.01,min(8,self.zoom*(factor or (1.2 if event.delta>0 else 1/1.2))))
        self.draw();return 'break'

    def press(self,event):self.drag=(event.x,event.y,*self.center)

    def move(self,event):
        if self.drag:
            x,y,cx,cy=self.drag
            self.center=(cx-(event.x-x)/self.zoom,cy-(event.y-y)/self.zoom);self.draw()

    def _reproject_live_tile(self,name,key,pw,ph):
        """Show the current reduction at a new pan/zoom until its exact ROI arrives."""
        old_key=self.live_key
        if (old_key is None or old_key[0]!=key[0] or old_key[1]!=key[1] or
                old_key[6:]!=key[6:] or name not in self.live_tiles):
            return None
        entry=self.live_tiles[name]
        if len(entry)<4:return None
        old_image=entry[0]
        sx0,sy0,sx1,sy1=entry[3]
        left=self.center[0]-pw/self.zoom/2
        top=self.center[1]-ph/self.zoom/2
        ix0,iy0=max(left,sx0),max(top,sy0)
        ix1,iy1=min(left+pw/self.zoom,sx1),min(top+ph/self.zoom,sy1)
        if ix1<=ix0 or iy1<=iy0:return None
        crop=((ix0-sx0)*old_image.width/(sx1-sx0),
              (iy0-sy0)*old_image.height/(sy1-sy0),
              (ix1-sx0)*old_image.width/(sx1-sx0),
              (iy1-sy0)*old_image.height/(sy1-sy0))
        size=(max(1,round((ix1-ix0)*self.zoom)),max(1,round((iy1-iy0)*self.zoom)))
        image=old_image.resize(size,Image.Resampling.BILINEAR,box=crop)
        return image,round((ix0-left)*self.zoom),30+round((iy0-top)*self.zoom)

    def draw(self):
        if self.single_image is not None and self.images.get('原图') is self.single_image:
            try:self.single_image.validate()
            except ValueError as error:
                self._cancel_single_preview(clear_cache=True)
                self.status.set(str(error))
                return
        if self.live_pair is not None:
            lazy_pair=getattr(self.live_pair[0][0][0],'pair',None)
            if lazy_pair is not None:
                try:lazy_pair.validate()
                except ValueError as error:
                    self.status.set(str(error))
                    self.export_button.configure(state='disabled')
                    # Keep the last canvas pixels intact until a new pair loads.
                    return
        self.canvas.delete('all');self.handles=[];self.canvas_title_ids={}
        if not self.images:
            self.canvas.create_window(self.canvas.winfo_width()/2,self.canvas.winfo_height()/2,window=self.empty_actions)
            return
        names=self.names();pw=max(1,self.canvas.winfo_width()//len(names));ph=max(1,self.canvas.winfo_height()-30)
        cx,cy=self.center
        key=self.preview_key()
        single_key=self._single_view_key()
        if single_key is not None:
            canvas_shape=single_key[4:]
            if self.single_canvas_shape!=canvas_shape:
                if self.single_canvas_shape is not None:
                    self._cancel_single_preview(clear_cache=True)
                self.single_canvas_shape=canvas_shape
            if self.single_exact_key!=single_key:
                cached=next((entry for entry in (self.single_fit_cache,self.single_local_cache)
                             if entry is not None and entry[0]==single_key),None)
                if cached is not None:
                    self._cancel_single_preview()
                    self.single_exact_key,self.single_exact_tile=cached
                    self.single_target_key=single_key
                    if not self.running:self.status.set('原图原像素精确视口已就绪')
                elif self.single_error_key!=single_key and self.single_outside_key!=single_key:
                    self._schedule_single_preview(single_key)
                    if not self.running:
                        self.status.set('原图抽样占位 · 原像素精确视口计算中')
        elif self.single_target_key is not None:
            self._cancel_single_preview()
        if (self.live_strong_partial_cache is not None and
                self.live_strong_partial_cache['geometry_key']!=
                (key[0],self.zoom,self.center,pw,ph,names)):
            self._clear_strong_partial()
        if self.live_pair is not None and self.live_key!=key:
            self.export_button.configure(state='disabled')
            current_geometry=(key[0],self.zoom,self.center,pw,ph,names)
            has_anchor=(self.live_anchor_cache is not None and
                        self.live_anchor_cache['geometry_key']==current_geometry and
                        self.live_anchor_cache['domain'][0]<=self.amount.get()/100<=
                        self.live_anchor_cache['domain'][1])
            if self.scale_dragging and self._large_siril_drag(names):
                if has_anchor:
                    self.status.set(f'快速近似 {self.amount.get():.0f}% · 松开后计算原像素精确预览')
                else:
                    self.status.set(f'强度 {self.amount.get():.0f}% · 松开后计算原像素精确预览')
            elif self.live_fast_key!=key:
                self.status.set(f'精确预览 {self.amount.get():.0f}% · 当前视口计算中')
            if self.live_rendering_key!=key:self.schedule_live()
        elif self.live_pair is not None and not self.running:
            # Returning to a previously completed strength/view is immediately
            # exportable. Cancel a queued/running intervening request before it
            # can write a stale progress label over this exact cached frame.
            superseded=False
            if self.live_after is not None:
                self.after_cancel(self.live_after);self.live_after=None
                superseded=True
            if self.live_future is not None and not self.live_future.done():
                self.live_token+=1;self.live_future.cancel()
                superseded=True
            preview_status=self.status.get().startswith((
                '精确预览','快速预览','强去星画面',
                '强去星原像素视口缓存','强度 ','预览失败'))
            if superseded or preview_status:
                self.live_display_token=self.live_token
                self.live_rendering_key=None
                if preview_status:
                    self.status.set(f'精确预览 {self.amount.get():.0f}% · 已就绪')
                if '已保存' not in self.result_label.cget('text'):
                    self.result_label.configure(text=f'精确预览 {self.amount.get():.0f}% · 未保存')
            self.export_button.configure(state='normal')
        compatible=self.live_key is not None and self.live_key[0]==key[0] and self.live_key[2:]==key[2:]
        fast_compatible=(self.live_key!=key and self.live_fast_key is not None and
                         self.live_fast_key[0]==key[0] and self.live_fast_key[2:]==key[2:] and
                         self.live_anchor_cache is not None and
                         self.live_anchor_cache['domain'][0]<=key[1]/100<=
                         self.live_anchor_cache['domain'][1] and
                         (self.live_fast_key==key or self.scale_dragging))
        for index,name in enumerate(names):
            x=index*pw
            title=name+(f' · {self.amounts[name]*100:.0f}%' if name in self.amounts else '')
            reprojected=None if compatible else self._reproject_live_tile(name,key,pw,ph)
            partial_bands=(self.live_partial_tiles.get(name,[]) if self.live_partial_key==key else [])
            if partial_bands:
                rest='余区快速近似' if fast_compatible and name in self.live_fast_tiles else '整幅更新中'
                title=f'{name} · {self.amount.get():.0f}%（原像素精确分段，{rest}）'
            elif fast_compatible and name in self.live_fast_tiles:
                shown=self.live_fast_key[1]
                stage='松开后精确计算' if self.scale_dragging else '精确计算中'
                title=(f'{name} · {shown:.0f}%（快速近似，{stage}）' if shown==key[1] else
                       f'{name} · {shown:.0f}%（快速近似，目标 {key[1]:.0f}%）')
            elif compatible and name in self.live_tiles:
                title=f'{name} · {self.live_key[1]:.0f}%'
                if self.live_key!=key:title+='（旧预览，更新中）'
            elif reprojected is not None:
                title=f'{name} · {self.amount.get():.0f}%（旧精确帧重采样，更新中）'
            elif name=='原图' and single_key is not None:
                title=('原图 · 原像素精确视口' if self.single_exact_key==single_key else
                       '原图 · 当前视口在照片外' if self.single_outside_key==single_key else
                       '原图 · 抽样占位，原像素读取失败' if self.single_error_key==single_key else
                       '原图 · 抽样占位，原像素精确视口计算中')
            elif name=='原图' and self.live_pair is not None:
                title='原图 · 快速视口，精确计算中'
            elif name!='原图' and self.live_pair is not None:
                title=f'{name} · 原图占位，精确预览计算中'
            self.canvas_title_ids[name]=self.canvas.create_text(
                x+12,15,text=title,anchor='w',fill='#eeeeee',font=('Microsoft YaHei UI',11))
            if fast_compatible and name in self.live_fast_tiles:
                tile,tx,ty=self.live_fast_tiles[name][:3]
                photo=ImageTk.PhotoImage(tile);self.handles.append(photo)
                self.canvas.create_image(x+tx,ty,image=photo,anchor='nw')
                for band,bx,by in partial_bands:
                    photo=ImageTk.PhotoImage(band);self.handles.append(photo)
                    self.canvas.create_image(bx,by,image=photo,anchor='nw',
                                             tags='strong-partial' if name=='强去星' else ())
                if index:self.canvas.create_line(x,0,x,ph+30,fill='#555555')
                continue
            if compatible and name in self.live_tiles:
                tile,tx,ty=self.live_tiles[name][:3]
                photo=ImageTk.PhotoImage(tile);self.handles.append(photo)
                self.canvas.create_image(x+tx,ty,image=photo,anchor='nw')
                for band,bx,by in partial_bands:
                    photo=ImageTk.PhotoImage(band);self.handles.append(photo)
                    self.canvas.create_image(bx,by,image=photo,anchor='nw',
                                             tags='strong-partial' if name=='强去星' else ())
                if index:self.canvas.create_line(x,0,x,ph+30,fill='#555555')
                continue
            im=self.images.get(name)
            if im is None and name!='原图' and self.live_pair is not None:
                im=self.images.get('原图')
            if im:
                if (name=='原图' and single_key is not None and
                        self.single_exact_key==single_key and self.single_exact_tile is not None):
                    tile,tx,ty=self.single_exact_tile
                    photo=ImageTk.PhotoImage(tile);self.handles.append(photo)
                    self.canvas.create_image(x+tx,ty,image=photo,anchor='nw')
                    continue
                left,top=cx-pw/self.zoom/2,cy-ph/self.zoom/2
                if isinstance(im,LargeTiffImage) or (isinstance(im,PyramidImage) and abs(self.zoom-1)<1e-9):
                    # Align reopened 16-bit TIFF pixels to the same integer
                    # source ROI and canvas origin as the live 1:1 tile. A
                    # fractional PIL box adds half-pixel bilinear blur here.
                    box=(max(0,int(np.floor(left))),max(0,int(np.floor(top))),
                         min(im.width,int(np.ceil(left+pw))),min(im.height,int(np.ceil(top+ph))))
                    resample=(Image.Resampling.BILINEAR if isinstance(im,LargeTiffImage)
                              else Image.Resampling.NEAREST)
                else:
                    box=(max(0,left),max(0,top),min(im.width,left+pw/self.zoom),min(im.height,top+ph/self.zoom))
                    resample=Image.Resampling.BILINEAR
                if box[2]>box[0] and box[3]>box[1]:
                    size=(max(1,round((box[2]-box[0])*self.zoom)),max(1,round((box[3]-box[1])*self.zoom)))
                    if isinstance(im,PyramidImage):
                        tile=im.resize(size,resample,box=box,cached_only=self.live_pair is not None)
                    else:
                        tile=im.resize(size,resample,box=box)
                    photo=ImageTk.PhotoImage(tile);self.handles.append(photo)
                    self.canvas.create_image(x+round((box[0]-left)*self.zoom),30+round((box[1]-top)*self.zoom),image=photo,anchor='nw')
            else:self.canvas.create_text(x+pw/2,ph/2,text='尚未计算',fill='#999999')
            if reprojected is not None:
                tile,tx,ty=reprojected
                photo=ImageTk.PhotoImage(tile);self.handles.append(photo)
                self.canvas.create_image(x+tx,ty,image=photo,anchor='nw')
            for band,tx,ty in partial_bands:
                photo=ImageTk.PhotoImage(band);self.handles.append(photo)
                self.canvas.create_image(tx,ty,image=photo,anchor='nw',
                                         tags='strong-partial' if name=='强去星' else ())
            if index:self.canvas.create_line(x,0,x,ph+30,fill='#555555')

    def open_folder(self):
        directory=self.export_directory
        if not directory or not directory.exists():return
        if os.name=='nt':os.startfile(directory)
        else:subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(directory)])

    def open_siril(self):
        if not self.session or not (self.session/'original.fits').exists():return
        gui=Path(self.siril.get()).with_name('siril.exe' if os.name=='nt' else 'siril')
        if not gui.is_file():self.status.set('未找到 Siril 图形程序');return
        subprocess.Popen([str(gui),'-i',str(self.session/'siril-local.ini'),str(self.session/'original.fits')],
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)

    def show_log(self):
        if getattr(self,'error_details',''):append_runtime_log('缩星',self.error_details)
        show_runtime_log(self)

    def close(self):
        if self.running:
            self.status.set('处理仍在运行，完成后再关闭窗口');return
        self.destroy()

    def destroy(self):
        self._cancel_single_preview(clear_image=True)
        self.scale_dragging=False
        self.live_token+=1
        self._clear_strong_partial()
        if getattr(self,'poll_after',None):
            self.after_cancel(self.poll_after);self.poll_after=None
        if self.live_after:
            self.after_cancel(self.live_after);self.live_after=None
        self.live_pool.shutdown(wait=True,cancel_futures=True)
        self.live_fast_pool.shutdown(wait=True,cancel_futures=True)
        for pair in self.lazy_pairs:pair.close()
        self.lazy_pairs=[]
        mapped=list(self.mapped_arrays)
        if self.live_pair is not None:
            for pair in self.live_pair[0]:mapped.extend(pair)
        for image in self.images.values():
            if isinstance(image,PyramidImage):mapped.extend(image.levels)
        seen=set()
        for array in mapped:
            pixels=getattr(array,'pixels',array)
            mapping=getattr(pixels,'_mmap',None)
            if mapping is not None and id(mapping) not in seen:
                seen.add(id(mapping));mapping.close()
        self.live_pair=None;self.images={};self.live_tiles={};self.handles=[];self.mapped_arrays=[]
        self.live_frame_cache.clear();self.live_component_cache.clear()
        self.live_partial_key=None;self.live_partial_tiles={}
        self.canvas_title_ids={}
        self.live_anchor_cache=None;self.live_fast_key=None;self.live_fast_tiles={}
        while not self.events.empty():
            try:self.events.get_nowait()
            except queue.Empty:break
        import gc
        gc.collect()
        for workspace in self.workspaces:workspace.cleanup()
        self.workspaces=[]
        super().destroy()


if __name__=='__main__':
    if os.name=='nt':
        import ctypes
        try:ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError,OSError):pass
    if os.environ.get('STAR_COMPARE_STREAM_SMOKE_REPORT'):
        from streaming_smoke import run
        import traceback
        application=App()
        try:
            result=run(application)
            Path(os.environ['STAR_COMPARE_STREAM_SMOKE_REPORT']).write_text(
                json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception:
            Path(os.environ['STAR_COMPARE_STREAM_SMOKE_REPORT']).write_text(
                traceback.format_exc(),encoding='utf-8')
            raise SystemExit(1)
        finally:
            try:application.destroy()
            except tk.TclError:pass
    elif os.environ.get('STAR_COMPARE_PAIR_SMOKE_REPORT'):
        from pair_smoke import run
        import traceback
        application=App()
        try:
            result=run(application)
            Path(os.environ['STAR_COMPARE_PAIR_SMOKE_REPORT']).write_text(
                json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception:
            Path(os.environ['STAR_COMPARE_PAIR_SMOKE_REPORT']).write_text(
                traceback.format_exc(),encoding='utf-8')
            raise SystemExit(1)
        finally:
            try:application.destroy()
            except tk.TclError:pass
    elif os.environ.get('STAR_COMPARE_SMOKE_REPORT'):
        from smoke import run
        import traceback
        application=App()
        try:
            result=run(application,Path(os.environ.get('STAR_COMPARE_SMOKE_ROOT',str(ROOT))))
            Path(os.environ['STAR_COMPARE_SMOKE_REPORT']).write_text(json.dumps(result,indent=2),encoding='utf-8')
        except Exception:
            Path(os.environ['STAR_COMPARE_SMOKE_REPORT']).write_text(traceback.format_exc(),encoding='utf-8')
            raise SystemExit(1)
        finally:
            try:application.destroy()
            except tk.TclError:pass
    else:
        session=None if '--toolbox' in sys.argv else Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'runs/galaxy-20260922'
        application=App(session if session is not None and (session/'input.json').exists() else None)
        application.mainloop()
