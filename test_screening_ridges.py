"""Screening-specific physical evidence, weak-tail, and temporal-gap regressions."""
import unittest
from dataclasses import asdict
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from meteor_screening_core import (
    ScreeningCandidate, ScreeningResult, _extend_source_ridge,
    classify_screening_proposal, screening_candidate_from_json,
    mark_temporal_repeats, merge_screening_proposals,
    screening_result_from_json, screening_ridge_shape, source_ridge_proposals,
    source_ridge_is_persistent,
)
from meteor_detection import candidate_feature_vector, prepare_ml_maps
from meteor_composer_core import content_distance_map
from meteor_screening_core import _screening_content_distance_map


class ScreeningRidgeTests(unittest.TestCase):
    def test_grayscale_content_distance_matches_shared_rgb_helper_exactly(self):
        rng = np.random.default_rng(2709)
        gray = rng.integers(0, 255, (211, 337), dtype=np.uint8).astype(np.float32)
        gray[:31] = 0
        gray[:, :18] = 0
        gray[80:124, 125:188] = 1
        expected = content_distance_map(np.repeat(gray[..., None], 3, axis=2))
        np.testing.assert_array_equal(_screening_content_distance_map(gray), expected)

    def test_cloud_width_and_faint_core_are_independent_of_exposure_and_scale(self):
        y, _x = np.mgrid[:360, :560]
        cloud = (35 + 25*np.exp(-.5*((y-190)/6)**2)).astype(np.float32)
        meteor = (35 + 3*np.exp(-.5*((y-100)/.7)**2)).astype(np.float32)
        for factor in (1, 2):
            for exposure in (.5, 1, 2):
                with self.subTest(scale=factor, exposure=exposure):
                    for image, row, expected_reject in ((cloud,190,True), (meteor,100,False)):
                        scaled = cv2.resize(image*exposure, (560*factor, 360*factor), interpolation=cv2.INTER_LINEAR)
                        shape = screening_ridge_shape(scaled, (70*factor,row*factor), (480*factor,row*factor))
                        self.assertEqual(shape['reject'], expected_reject)

    def test_single_sided_rock_step_has_no_luminous_core(self):
        gray = np.full((360,560),100,np.float32)
        gray[150:] = 5
        self.assertTrue(screening_ridge_shape(gray,(70,150),(480,150))['reject'])

    def test_faint_tail_and_disconnected_core_keep_entire_candidate(self):
        y,x = np.mgrid[:240,:560]
        amplitude = 1 + 14*np.exp(-.5*((x-285)/45)**2)
        amplitude[:,220:242] = .4
        gray = (35+amplitude*np.exp(-.5*((y-120)/.8)**2)).astype(np.float32)
        self.assertFalse(screening_ridge_shape(gray,(100,120),(440,120))['reject'])

    def test_source_extension_follows_weak_tail_but_stops_before_isolated_star(self):
        y,x = np.mgrid[:240,:560]
        envelope = np.where((x>=115)&(x<=405),2+12*np.exp(-.5*((x-280)/50)**2),0)
        gray = (35+envelope*np.exp(-.5*((y-120)/.7)**2)).astype(np.float32)
        cv2.circle(gray,(455,120),2,150,-1)
        start,end = _extend_source_ridge(gray,np.ones(gray.shape,np.uint8)*255,(245,120),(280,120))
        self.assertLess(start[0],150)
        self.assertGreater(end[0],380)
        self.assertLess(end[0],430)
        self.assertLess(abs(start[1]-120)+abs(end[1]-120),4)

    def test_source_proposals_require_transience_after_local_exposure_match(self):
        base = np.full((360,560),25,np.float32)
        cv2.line(base,(120,100),(400,160),70,1,cv2.LINE_AA)
        sky = np.ones(base.shape,np.uint8)*255
        self.assertEqual(source_ridge_proposals(base*2,base,sky),[])
        self.assertTrue(source_ridge_proposals(base,np.full_like(base,25),sky))
        self.assertEqual(source_ridge_proposals(base,np.full_like(base,25),np.zeros_like(sky)),[])

    def test_unregistered_fixed_ridge_survives_exposure_and_small_light_drift(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(160,110),(195,110),90,1)
        neighbors=[]
        for factor,shift in ((.6,(2,1)),(1.4,(-2,-1))):
            neighbor=np.full_like(gray,25)
            cv2.line(neighbor,(160+shift[0],110+shift[1]),(195+shift[0],110+shift[1]),90,1)
            neighbors.append(np.repeat(np.clip(neighbor*factor,0,255).astype(np.uint8)[...,None],3,axis=2))
        self.assertTrue(source_ridge_is_persistent(gray,(160,110),(195,110),neighbors))

    def test_two_exposures_or_moving_track_do_not_prove_fixed_structure(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(160,110),(195,110),90,1)
        same=np.repeat(gray.astype(np.uint8)[...,None],3,axis=2)
        blank=np.full_like(same,25)
        self.assertFalse(source_ridge_is_persistent(gray,(160,110),(195,110),[same]))
        self.assertFalse(source_ridge_is_persistent(gray,(160,110),(195,110),[same,blank]))
        moving=blank.copy()
        cv2.line(moving,(200,110),(235,110),(90,90,90),1)
        self.assertFalse(source_ridge_is_persistent(gray,(160,110),(195,110),[same,moving]))

    def test_flickering_ridge_uses_neighbor_noise_instead_of_current_brightness(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(160,110),(195,110),225,1)
        neighbors=[]
        for brightness,offset in ((35,1),(45,-1)):
            neighbor=np.full((240,560,3),25,np.uint8)
            cv2.line(neighbor,(160,110+offset),(195,110+offset),(brightness,)*3,1)
            neighbors.append(neighbor)
        self.assertTrue(source_ridge_is_persistent(gray,(160,110),(195,110),neighbors))

    def test_neighbor_peak_does_not_subtract_itself_in_a_fixed_side_band(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(160,113),(195,113),90,1)
        neighbors=[]
        for row in (114,115):
            neighbor=np.full((240,560,3),25,np.uint8)
            cv2.line(neighbor,(160,row),(195,row),(90,)*3,1)
            neighbors.append(neighbor)
        self.assertTrue(source_ridge_is_persistent(gray,(160,110),(195,110),neighbors))

    def test_oversampled_short_track_does_not_turn_neighbor_noise_into_persistence(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(160,110),(175,110),90,1)
        random=np.random.default_rng(142)
        neighbors=[]
        for _ in range(2):
            noise=np.clip(25+random.normal(0,4,gray.shape),0,255).astype(np.uint8)
            neighbors.append(np.repeat(noise[...,None],3,axis=2))
        self.assertFalse(source_ridge_is_persistent(gray,(160,110),(175,110),neighbors))

    def test_isolated_neighbor_stars_cannot_prove_a_persistent_ridge(self):
        gray=np.full((240,560),25,np.float32)
        cv2.line(gray,(100,110),(420,110),70,1)
        stars=np.full((240,560,3),25,np.uint8)
        for point in ((120,110),(210,111),(320,109),(400,110)):
            cv2.circle(stars,point,2,(180,180,180),-1)
        self.assertFalse(source_ridge_is_persistent(gray,(100,110),(420,110),[stars,stars.copy()]))

    def test_source_supplement_rejects_fixed_lights_missing_from_registered_reference(self):
        gray=np.full((360,560),25,np.float32)
        cv2.line(gray,(120,100),(400,160),70,1,cv2.LINE_AA)
        neighbor=np.repeat(gray.astype(np.uint8)[...,None],3,axis=2)
        sky=np.ones(gray.shape,np.uint8)*255
        reference=np.full_like(gray,25)
        self.assertTrue(source_ridge_proposals(gray,reference,sky,[neighbor]))
        self.assertEqual(source_ridge_proposals(gray,reference,sky,[neighbor,neighbor.copy()]),[])

    def test_thousand_source_segments_have_bounded_physical_profiling(self):
        gray=np.full((360,560),25,np.float32)
        cv2.line(gray,(120,100),(400,160),70,1,cv2.LINE_AA)
        detector=MagicMock()
        detector.detect.return_value=(np.repeat(np.array([[[120,100,400,160]]],np.float32),1000,axis=0),None,None,None)
        with patch('meteor_screening_core.cv2.createLineSegmentDetector',return_value=detector), \
             patch('meteor_screening_core.screening_ridge_shape',wraps=screening_ridge_shape) as physical:
            source_ridge_proposals(gray,np.full_like(gray,25),np.ones(gray.shape,np.uint8)*255)
        self.assertGreater(physical.call_count, 0)
        self.assertLessEqual(physical.call_count, 184)

    def test_verified_long_tail_replaces_short_core_without_duplicate(self):
        trails=merge_screening_proposals([((245,120),(280,120),80)], [((115,120),(405,120),90)])
        self.assertEqual(len(trails),1)
        self.assertLessEqual(min(trails[0][0][0],trails[0][1][0]),115)
        self.assertGreaterEqual(max(trails[0][0][0],trails[0][1][0]),405)

    def test_separate_parallel_and_shallow_crossing_trails_are_not_merged(self):
        for supplemental in (((100,123),(440,123),90),((100,107),(440,133),90)):
            with self.subTest(supplemental=supplemental):
                trails=merge_screening_proposals([((100,120),(440,120),80)],[supplemental])
                self.assertEqual(len(trails),2)

    def test_motion_uses_original_sequence_gaps_and_protects_manual_labels(self):
        def sequence(positions):
            return [ScreeningResult(str(i),[ScreeningCandidate((20+i*35,60),(75+i*35,60),80)],80,
                                    sequence_index=i) for i in positions]
        sparse=sequence((0,4,8))
        mark_temporal_repeats(sparse,(360,560))
        self.assertTrue(all(result.candidates for result in sparse))
        gap=sequence((0,1,3))
        gap[1].candidates[0].label='meteor'
        mark_temporal_repeats(gap,(360,560))
        confirmed, = gap[1].candidates
        self.assertEqual((confirmed.label, confirmed.score), ("meteor", 80))
        for side in (gap[0], gap[2]):
            moving, = side.candidates
            self.assertEqual((moving.score, moving.detection_score, moving.temporal_status),
                             (49, 80, "continuous_motion"))

    def test_sequence_index_round_trip_and_legacy_default(self):
        self.assertEqual(screening_result_from_json({'path':'frame','sequence_index':17}).sequence_index,17)
        self.assertEqual(screening_result_from_json({'path':'frame'}).sequence_index,-1)

    def test_merged_aircraft_core_keeps_neighbor_motion_evidence(self):
        # Real RAW proposals: the middle merged fit shifts by about six pixels
        # across the neighboring shorter cores, but motion remains consistent.
        lines=[((161,291),(126,247)),((157,294),(202,352)),
               ((192,330),(216,360)),((238,389),(216,362))]
        results=[ScreeningResult(str(i),[ScreeningCandidate(a,b,80)],80,sequence_index=i)
                 for i,(a,b) in enumerate(lines)]
        mark_temporal_repeats(results,(934,1400))
        moving, = results[1].candidates
        self.assertEqual((moving.score, moving.detection_score, moving.temporal_status),
                         (49, 80, "continuous_motion"))
        self.assertGreaterEqual(moving.temporal_matches, 2)

    def test_two_adjacent_exposure_pieces_alone_are_not_aircraft_proof(self):
        results=[ScreeningResult('first',[ScreeningCandidate((20,60),(75,60),80)],80),
                 ScreeningResult('second',[ScreeningCandidate((76,60),(131,60),80)],80)]
        mark_temporal_repeats(results,(360,560))
        self.assertTrue(all(result.candidates for result in results))

    def test_faint_tail_keeps_same_model_core_evidence_and_matching_features(self):
        source=np.full((240,560,3),20,np.uint8)
        base=source.copy()
        cv2.line(source,(80,100),(450,100),(23,23,23),1)
        cv2.line(source,(240,100),(300,100),(64,64,64),1)
        maps=prepare_ml_maps(source,base)
        # A model using local source contrast naturally gives the bright core
        # stronger evidence than its much longer, mostly faint envelope.
        model={'base_raw':0,'learning_rate':1,'trees':[{
            'left':[1,-1,-1],'right':[2,-1,-1], 'feature':[15,-1,-1],
            'threshold':[20,0,0],'value':[0,-1.4,1.4]}]}
        full_score,_,_,_=classify_screening_proposal(maps,(80,100),(450,100),100,model)
        evidence={}
        merged=merge_screening_proposals([((240,100),(300,100),85)],
                                        [((80,100),(450,100),100)],evidence)
        start,end,legacy=merged[0]
        score,features,feature_start,feature_end=classify_screening_proposal(
            maps,start,end,legacy,model,evidence[(start,end)])
        self.assertGreater(score,full_score)
        self.assertEqual((feature_start,feature_end),((240,100),(300,100)))
        np.testing.assert_array_equal(features,candidate_feature_vector(maps,(240,100),(300,100),85))
        candidate=ScreeningCandidate(start,end,score,features=features.tolist(),
                                     classification_start=feature_start,classification_end=feature_end)
        restored=screening_candidate_from_json(asdict(candidate))
        self.assertEqual(restored.classification_start,feature_start)
        self.assertEqual(restored.features,candidate.features)
        legacy_candidate=screening_candidate_from_json({'start':[1,2],'end':[3,4],'score':75})
        self.assertIsNone(legacy_candidate.classification_start)

    def test_core_evidence_does_not_raise_confidence_without_model_or_narrow_core(self):
        source=np.full((240,560,3),20,np.uint8)
        maps=prepare_ml_maps(source,source)
        score,_,start,end=classify_screening_proposal(maps,(80,100),(450,100),30,None,
                                                     ((240,100),(300,100),100))
        self.assertEqual((score,start,end),(30,None,None))
        model={'base_raw':-1,'learning_rate':1,'trees':[]}
        score,_,start,end=classify_screening_proposal(maps,(80,100),(450,100),30,model,
                                                     ((240,100),(300,100),100))
        self.assertEqual((start,end),(None,None))
        self.assertLess(score,58)


if __name__=='__main__':
    unittest.main()
