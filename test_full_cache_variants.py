"""Focused real-TIFF checks for 16-bit and 8-bit full-image cache reuse."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import threading
import time
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

import meteor_composer as composer


class FullCacheVariantTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(prefix='meteor-full-cache-test-')
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)

    def make_tiff(self,name,value):
        path=self.folder/name
        image=np.full((24,32,3),value,np.uint16)
        image[0,0]=[255,256,65535]
        tifffile.imwrite(path,image,photometric='rgb')
        return path

    def cache(self,precision_budget=1<<20,display_budget=1<<20,pinned=()):
        state=SimpleNamespace(
            preview_cache_lock=threading.RLock(),full_display_cache=OrderedDict(),
            full_precision_cache=OrderedDict(),full_cache_inflight={},
            full_display_cache_bytes=0,full_precision_cache_bytes=0,
            full_display_cache_budget=display_budget,
            full_precision_cache_budget=precision_budget,
            full_cache_pinned_paths={str(path) for path in pinned},
        )
        state._cached_full_image=MethodType(composer.MeteorComposer._cached_full_image,state)
        return state

    def test_pack_every_16bit_value_exactly_without_alias(self):
        precise=np.arange(65536,dtype=np.uint16).reshape(256,256)
        display=composer.display_from_uint16(precise)
        np.testing.assert_array_equal(display,precise>>8)
        self.assertFalse(np.shares_memory(display,precise))

    def test_eight_bit_source_display_roundtrips_through_precision(self):
        path=self.folder/'source.png'
        pixels=np.array([[[0,1,254],[255,128,7]]],dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        state=self.cache()
        precise=state._cached_full_image(path,True)
        display=state._cached_full_image(path,False)
        np.testing.assert_array_equal(display,pixels)
        np.testing.assert_array_equal(precise,pixels.astype(np.uint16)*257)

    def test_ready_precision_serves_display_without_second_tiff_read(self):
        path=self.make_tiff('source.tif',32768)
        state=self.cache()
        real_read=composer.read_image_for_preview
        with patch.object(composer,'read_image_for_preview',wraps=real_read) as read:
            precise=state._cached_full_image(path,True)
            display=state._cached_full_image(path,False)
            self.assertEqual(read.call_count,1)
        self.assertEqual(display.dtype,np.uint8)
        np.testing.assert_array_equal(display,precise>>8)
        self.assertFalse(np.shares_memory(display,precise))
        self.assertEqual(state.full_precision_cache_bytes,precise.nbytes)
        self.assertEqual(state.full_display_cache_bytes,display.nbytes)
        self.assertEqual(state.full_cache_inflight,{})

    def test_display_only_does_not_retain_precision_and_normal_warm_path(self):
        path=self.make_tiff('fast.tif',43210)
        state=self.cache()
        real_read=composer.read_image_for_preview
        with patch.object(composer,'read_image_for_preview',wraps=real_read) as read:
            display=state._cached_full_image(path,False)
            self.assertEqual(read.call_count,1)
            self.assertFalse(state.full_precision_cache)
            warmed=composer.MeteorComposer._cached_display_with_precision(state,path)
            self.assertIs(warmed,display)
            self.assertEqual(read.call_count,2)
            self.assertEqual(len(state.full_precision_cache),1)
        self.assertEqual(int(display[1,1,0]),43210>>8)

    def test_identity_invalidation_and_lru_pin_budget(self):
        first=self.make_tiff('first.tif',1000)
        second=self.make_tiff('second.tif',50000)
        bytes_per_precise=24*32*3*2
        state=self.cache(precision_budget=bytes_per_precise,pinned=(first,))
        real_read=composer.read_image_for_preview
        with patch.object(composer,'read_image_for_preview',wraps=real_read) as read:
            original=state._cached_full_image(first,True)
            state._cached_full_image(second,True)
            self.assertEqual(read.call_count,2)
            self.assertEqual(list(state.full_precision_cache)[0][0],str(first))
            self.assertEqual(state.full_precision_cache_bytes,original.nbytes)
            display=state._cached_full_image(first,False)
            self.assertEqual(read.call_count,2)
            self.assertEqual(int(display[1,1,0]),1000>>8)
            self.make_tiff('first.tif',32000)
            stat=first.stat()
            os.utime(first,ns=(stat.st_atime_ns,stat.st_mtime_ns+1_000_000_000))
            changed=state._cached_full_image(first,True)
            self.assertEqual(read.call_count,3)
            self.assertEqual(int(changed[1,1,0]),32000)
            new_display=state._cached_full_image(first,False)
            self.assertEqual(read.call_count,3)
            self.assertEqual(int(new_display[1,1,0]),32000>>8)
        self.assertEqual(state.full_cache_inflight,{})

    def test_failed_read_releases_inflight_slot(self):
        path=self.make_tiff('failure.tif',12345)
        state=self.cache()
        with patch.object(composer,'read_image_for_preview',side_effect=OSError('test failure')):
            with self.assertRaises(OSError):state._cached_full_image(path,True)
        self.assertEqual(state.full_cache_inflight,{})
        frame=state._cached_full_image(path,True)
        self.assertEqual(int(frame[1,1,0]),12345)

    def test_normal_preview_worker_keeps_fast_source_display_only(self):
        source=self.make_tiff('source.tif',30000)
        base=self.make_tiff('base.tif',10000)
        state=self.cache()
        state.preview_cache=OrderedDict()
        state._file_identity=composer.MeteorComposer._file_identity
        state._cached_display_with_precision=MethodType(
            composer.MeteorComposer._cached_display_with_precision,state)
        state._store_layer_preview_locked=lambda _key,_image:None
        state._store_preview_payload_locked=lambda key,payload:state.preview_cache.__setitem__(key,payload)
        real_read=composer.read_image_for_preview
        with patch.object(composer,'read_image_for_preview',wraps=real_read) as read, \
             patch.object(composer.psutil,'virtual_memory',return_value=SimpleNamespace(available=1<<30)):
            result=composer.MeteorComposer._load_preview_worker(
                state,source,source,source,source,base,'test',1)
        self.assertEqual(read.call_count,2)
        self.assertEqual(int(result[3][1,1,0]),30000>>8)
        self.assertEqual(int(result[6][1,1,0]),10000>>8)
        self.assertEqual({key[0] for key in state.full_display_cache},{str(source),str(base)})
        self.assertEqual({key[0] for key in state.full_precision_cache},{str(base)})

    def test_cross_precision_owners_decode_once_and_keep_variants_separate(self):
        path=self.make_tiff('shared.tif',42000)
        state=self.cache()
        started=threading.Event();release=threading.Event()
        real_read=composer.read_image_for_preview
        reads=[]
        def gated(target):
            reads.append(target);started.set()
            self.assertTrue(release.wait(3))
            return real_read(target)
        identity=composer.MeteorComposer._file_identity(path)
        with patch.object(composer,'read_image_for_preview',side_effect=gated):
            with ThreadPoolExecutor(max_workers=2) as pool:
                precise_future=pool.submit(state._cached_full_image,path,True)
                self.assertTrue(started.wait(3))
                display_future=pool.submit(state._cached_full_image,path,False)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    with state.preview_cache_lock:
                        joined=state.full_decode_inflight[identity].owners==2
                    if joined:break
                    time.sleep(.001)
                self.assertTrue(joined)
                release.set()
                precise=precise_future.result(timeout=3)
                display=display_future.result(timeout=3)
        self.assertEqual(len(reads),1)
        np.testing.assert_array_equal(display,precise>>8)
        self.assertFalse(np.shares_memory(display,precise))
        self.assertEqual(state.full_precision_cache_bytes,precise.nbytes)
        self.assertEqual(state.full_display_cache_bytes,display.nbytes)
        self.assertEqual(state.full_cache_inflight,{})
        self.assertEqual(state.full_decode_inflight,{})

    def test_joined_failure_is_shared_then_next_request_retries(self):
        path=self.make_tiff('shared-failure.tif',12000)
        state=self.cache()
        started=threading.Event();release=threading.Event()
        failure=OSError('one injected decode failure')
        calls=[]
        def failed(target):
            calls.append(target);started.set()
            self.assertTrue(release.wait(3))
            raise failure
        identity=composer.MeteorComposer._file_identity(path)
        def request(precision):
            try:state._cached_full_image(path,precision)
            except BaseException as exc:return exc
            raise AssertionError('expected shared failure')
        with patch.object(composer,'read_image_for_preview',side_effect=failed):
            with ThreadPoolExecutor(max_workers=3) as pool:
                first=pool.submit(request,False)
                self.assertTrue(started.wait(3))
                second=pool.submit(request,True)
                third=pool.submit(request,False)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    with state.preview_cache_lock:
                        joined=state.full_decode_inflight[identity].owners==2
                    if joined:break
                    time.sleep(.001)
                self.assertTrue(joined)
                release.set()
                errors=[future.result(timeout=3) for future in (first,second,third)]
        self.assertEqual(len(calls),1)
        self.assertTrue(all(error is failure for error in errors))
        self.assertEqual(state.full_cache_inflight,{})
        self.assertEqual(state.full_decode_inflight,{})
        self.assertFalse(state.full_precision_cache or state.full_display_cache)
        precise=state._cached_full_image(path,True)
        display=state._cached_full_image(path,False)
        np.testing.assert_array_equal(display,precise>>8)

    def test_display_only_releases_transient_decode_after_publication(self):
        path=self.make_tiff('display-only.tif',16000)
        state=self.cache()
        display=state._cached_full_image(path,False)
        self.assertEqual(int(display[1,1,0]),16000>>8)
        self.assertEqual(state.full_decode_inflight,{})
        self.assertFalse(state.full_precision_cache)

    def test_warm_helper_and_direct_display_publish_only_one_accounted_frame(self):
        path=self.make_tiff('publication-race.tif',25000)
        state=self.cache()
        read_started=threading.Event();release_read=threading.Event()
        direct_packed=threading.Event();release_direct=threading.Event()
        real_read=composer.read_image_for_preview
        real_pack=composer.display_from_uint16
        reads=[]
        def gated_read(target):
            reads.append(target);read_started.set()
            self.assertTrue(release_read.wait(3))
            return real_read(target)
        def gated_pack(frame):
            display=real_pack(frame)
            if threading.current_thread().name=='direct-display':
                direct_packed.set()
                self.assertTrue(release_direct.wait(3))
            return display
        def direct():
            threading.current_thread().name='direct-display'
            return state._cached_full_image(path,False)
        def warm():
            threading.current_thread().name='warm-helper'
            return composer.MeteorComposer._cached_display_with_precision(state,path)
        identity=composer.MeteorComposer._file_identity(path)
        with patch.object(composer,'read_image_for_preview',side_effect=gated_read), \
             patch.object(composer,'display_from_uint16',side_effect=gated_pack):
            with ThreadPoolExecutor(max_workers=2) as pool:
                direct_future=pool.submit(direct)
                self.assertTrue(read_started.wait(3))
                warm_future=pool.submit(warm)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    with state.preview_cache_lock:
                        joined=state.full_decode_inflight[identity].owners==2
                    if joined:break
                    time.sleep(.001)
                self.assertTrue(joined)
                release_read.set()
                try:
                    self.assertTrue(direct_packed.wait(3))
                    warm_display=warm_future.result(timeout=3)
                finally:
                    release_direct.set()
                direct_display=direct_future.result(timeout=3)
        self.assertIs(direct_display,warm_display)
        self.assertEqual(len(reads),1)
        self.assertEqual(state.full_display_cache_bytes,warm_display.nbytes)
        self.assertEqual(len(state.full_display_cache),1)
        self.assertEqual(state.full_cache_inflight,{})
        self.assertEqual(state.full_decode_inflight,{})


if __name__=='__main__':unittest.main()
