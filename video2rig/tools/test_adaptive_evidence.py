"""Regression at evidence boundaries: never invent metric length/direction from bad support."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_adaptive_evidence import make_rig, make_cameras, generate_gt, project, FPS
from v2r.adaptive_evidence import AdaptiveEvidence, _short_bridge, rigid_segments
from v2r.solve_layered import solve_layered


class EvidenceGates(unittest.TestCase):
    def setUp(self):
        self.rig, (_, self.parent, self.tip) = make_rig()
        self.studio = make_cameras()
        self.X = generate_gt(self.rig)
        self.uv, _ = project(self.studio, self.X)
        self.w = np.full(self.uv.shape[:-1], .8)

    def gates(self, uv=None, X=None, w=None, studio=None):
        return AdaptiveEvidence(self.rig, self.studio if studio is None else studio,
                                self.uv if uv is None else uv, self.w if w is None else w,
                                self.X if X is None else X, FPS, 'cpu')

    def test_exact_motion_alone_is_not_deformation(self):
        self.assertFalse(self.gates().active)
        rig = deepcopy(self.rig)
        rig['world_matrix'][0][0] = 1.8
        self.assertEqual(rigid_segments(rig), [])

    def test_parent_occlusion_does_not_discount_reliable_child(self):
        self.w[16:18,0,self.parent] = .001
        e = self.gates()
        self.assertEqual(e.summary['short_depth_bridges'], 2)
        self.assertTrue(torch.all(e.tri_mix[:,self.tip]==1))
        self.assertTrue(torch.all(e.pos_mix==1))

    def test_only_short_bracketed_missing_components_get_a_prior(self):
        self.w[16:19,0,self.tip] = 0
        self.w[24:27,:,self.tip] = 0
        self.w[:2,:,self.tip] = 0
        e = self.gates()
        self.assertEqual(e.summary['short_depth_bridges'], 3)
        self.assertEqual(e.summary['short_direction_bridges'], 3)
        self.assertEqual(e.summary['unbridged_low_support'], 2)
        self.assertTrue(torch.all(e.pos_mix==1))
        self.assertTrue(torch.all(e.depth_mix==1))
        s=e.single[:,e.d==self.tip].flatten()
        self.assertFalse(s[25]); self.assertTrue(s[17]); self.assertFalse(s[0])
        anchor=np.array([1,0,0,0,0,0,0,0,1],bool)[:,None]
        u=np.zeros((len(anchor),1,3)); u[...,0]=1
        self.assertFalse(_short_bridge(anchor,u,30)[1].any())  # >220ms
        u[-1,0,0]=-1
        self.assertFalse(_short_bridge(anchor,u,60)[1].any())  # opposite orientations

    def test_collinear_rays_cannot_establish_length(self):
        studio=deepcopy(self.studio); studio['cams'][1]=studio['cams'][0].copy()
        X=self.X.copy(); X[:,self.tip]+=.8*(X[:,self.tip]-X[:,self.parent])
        uv,_=project(studio,X)
        e=self.gates(uv,X,studio=studio)
        self.assertEqual(e.summary['direction_segment_frames'],0)
        self.assertGreater(e.summary['ambiguous_stereo_depth'],0)
        self.assertTrue(torch.all(e.pos_mix==1))
        self.assertFalse(e.has_bridge)

    def test_replacing_length_keeps_orientation_and_protects_other_points(self):
        X=self.X.copy(); X[14:20,self.tip]+=.6*(X[14:20,self.tip]-X[14:20,self.parent])
        uv,_=project(self.studio,X)
        e=self.gates(uv,X)
        self.assertEqual(e.summary['direction_segment_frames'],6)
        self.assertFalse(e.has_bridge)
        other=[i for i in range(self.w.shape[2]) if i!=self.tip]
        self.assertTrue(torch.all(e.pos_mix[:,:,other]==1)); self.assertTrue(torch.all(e.tri_mix[:,other]==1))
        self.assertLess(float(e.pos_mix[17,:,self.tip].max()),.03)
        self.assertLess(float(e.depth_mix[17,self.tip]),.03)
        pred=torch.tensor(self.uv,dtype=torch.float32,requires_grad=True)
        terms=e.extra_terms(pred,torch.tensor(self.X,dtype=torch.float32),300,1,self.rig['size'])
        self.assertLess(float(terms['segment_direction'].detach()),1e-10)
        terms['segment_direction'].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_animate_dispatches_and_records_decisions_without_artist_input(self):
        from v2r import pipeline
        from v2r.solve_temporal import fit_temporal
        uv=self.uv[:5].copy()+np.random.default_rng(14).normal(0,.08,self.uv[:5].shape)
        w=self.w[:5]; frame=np.zeros((480,1280,3),np.uint8)
        def short_solve(*args, **opts):
            self.assertIs(opts['adaptive_evidence'],True)
            return fit_temporal(*args,**opts,iters=4,warm_iters=4,verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name, cfg in [('rig',self.rig),('studio',self.studio)]:
                (folder/(name+'.json')).write_text(json.dumps(cfg),encoding='utf8')
            with (patch.object(pipeline,'read_video_frames',return_value=([frame]*5,FPS)),
                  patch.object(pipeline,'load_reader',return_value=(None,None)),
                  patch.object(pipeline,'run_reader',return_value=(uv,w,np.zeros_like(w),{})),
                  patch.object(pipeline,'make_diagnostic_video'),patch.object(pipeline,'run_blender') as export,
                  patch('v2r.solve_temporal.fit_temporal',side_effect=short_solve)):
                out,_,summary=pipeline.animate(folder,'clip.mp4',solver='adaptive',calib_mode='off',split='half',render=False,device='cpu')
            self.assertEqual(summary['solver'],'adaptive')
            self.assertTrue(json.loads((Path(out)/'solver.json').read_text())['adaptive_evidence']['enabled'])
            self.assertTrue((Path(out)/'motion.npz').exists())
            export.assert_called_once()

    def test_layered_runs_each_stage_without_secondary_feedback(self):
        # 'upper' is the only primary active bone, 'lower' is solved in stage B.
        uv=self.uv[:5].copy()+np.random.default_rng(12).normal(0,.08,self.uv[:5].shape)
        w=self.w[:5].copy(); w[2,:,self.tip]=0
        sol=solve_layered(self.rig,self.studio,uv,w,self.X[:5],FPS,mode='temporal',device='cpu',
                          adaptive_evidence=True, primary_re='^upper$', iters=4, warm_iters=4,
                          secondary_iters=4, verbose=False)
        info=sol['solver_info']
        self.assertTrue(info['stage_a']['adaptive_evidence']['enabled'])
        self.assertEqual(info['stage_b']['adaptive_evidence']['short_direction_bridges'],1)
        self.assertEqual(info['check']['primary_eul_max_change_rad'],0.)
        self.assertTrue(np.isfinite(sol['kp']).all())


if __name__=='__main__':
    unittest.main()
