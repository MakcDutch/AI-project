"""Focused isolated-research policy tests; live evidence is recorded separately."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock
import numpy as np
from tello_nav.simulation.depth_provider import Estimate, validate_navigation_report
from tello_nav.simulation.research_exchange import PredictionWriter, read_prediction
from tello_nav.simulation.research_safety import (Observation, Supervisor, Velocity,
    CommandBoundary, arbitrate, gt_clearance, health_problem)
from tello_nav.simulation.rgb_camera import Intrinsics

class ResearchSafetyTests(unittest.TestCase):
    def observation(self):
        return Observation(10.,10.,10.,10.,10.,10.,10.,True,False,3.,0.,0.,1.5,.1,90.,0.,0.,5.)
    def estimate(self):
        return Estimate(1,5.,10.,np.full((6,8),4.,dtype='f4'),10.05,.05,'da3',1.,'cal')
    def gate(self,e=None,now=10.1,reason=None,request=Velocity(.15)):
        return arbitrate(request,e or self.estimate(),now,reason,calibration_id='cal',shape=(6,8))
    def test_original_receipt_deadline_includes_exchange(self):
        self.assertEqual(self.gate()[0],Velocity(.15))
        self.assertEqual(self.gate(now=10.151),(Velocity(),'stale_depth'))
        self.assertEqual(self.gate(now=9.9),(Velocity(),'stale_depth'))
    def test_invalid_maps_and_geometry_never_translate(self):
        for e in (replace(self.estimate(),depth=np.full((6,8),np.nan,dtype='f4')),
                  replace(self.estimate(),calibration_id='wrong'),
                  replace(self.estimate(),depth=np.ones((3,8),dtype='f4'))):
            self.assertEqual(self.gate(e)[0],Velocity())
    def test_supervisor_and_operator_override_model_forward(self):
        self.assertEqual(self.gate(reason='GT clearance <= 1.0 m'),(Velocity(),'safety_supervisor'))
        self.assertEqual(self.gate(reason='operator stop'),(Velocity(),'operator_stop'))
    def test_no_side_reverse_vertical_or_excessive_speed(self):
        for v in (Velocity(.21),Velocity(-.1),Velocity(.1,.01),Velocity(0,0,.01),Velocity(0,0,0,1)):
            self.assertEqual(self.gate(request=v),(Velocity(),'safety_supervisor'))
    def test_independent_inputs_all_fail_closed(self):
        o=self.observation();self.assertIsNone(health_problem(o,True))
        for fault in (replace(o,clearance=.8),replace(o,clearance=None),replace(o,collision=True),
                      replace(o,connected=False),replace(o,clock_received=9.),replace(o,contacts_verified=None),
                      replace(o,y=.8),replace(o,x=4.8),replace(o,yaw=120),replace(o,speed=.5)):
            self.assertIsNotNone(health_problem(fault,True))
    def test_supervisor_latches_and_heartbeat_expiry_blocks(self):
        clock=[10.];s=Supervisor(self.observation,lambda:False,clock=lambda:clock[0]);s.step()
        self.assertIsNone(s.status()[0]);clock[0]=10.2
        self.assertEqual(s.status()[0],'supervisor unresponsive')
        s.stop('collision');s.step();self.assertEqual(s.status()[0],'collision')
    def test_gt_sweep_excludes_floor_and_keeps_frontal_hazard(self):
        k=Intrinsics(8,6,(5,0,4,0,5,3,0,0,1))
        z=np.full((6,8),4.,dtype='f4')
        self.assertAlmostEqual(gt_clearance(z,k,(.132,0,.26)),3.632,places=3)
        z[2:4,3:5]=.8
        self.assertLess(gt_clearance(z,k,(.132,0,.26)),1.)
        z[:]=np.nan;self.assertIsNone(gt_clearance(z,k,(.132,0,.26)))
    def test_command_boundary_sends_only_arbitrated_zero(self):
        async def check():
            now=time.monotonic();o=replace(self.observation(),now=now)
            s=Supervisor(lambda:o,lambda:True);s.step()
            adapter=type('Sink',(),{'send':AsyncMock()})()
            b=CommandBoundary(adapter,s,'cal',(6,8))
            await b.dispatch(Velocity(.15),replace(self.estimate(),received=now,processed=now))
            adapter.send.assert_awaited_once_with(Velocity())
        asyncio.run(check())
    def test_atomic_prediction_exchange_preserves_bytes_and_times(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'prediction.npz';w=PredictionWriter(path);e=self.estimate()
            w.publish(e);deadline=time.monotonic()+2
            while not path.exists() and time.monotonic()<deadline:time.sleep(.01)
            got=read_prediction(path);w.close()
            np.testing.assert_array_equal(got.depth,e.depth)
            self.assertEqual((got.received,got.timestamp,got.index),(e.received,e.timestamp,e.index))
            self.assertEqual(self.gate(got,now=10.2)[1],'stale_depth')
    def test_actual_controller_depth_changes_request_before_supervisor(self):
        from tello_nav.controller import ControllerConfig, ReactiveController
        from tello_nav.simulation.safety_monitor import Limits, map_command
        sim=[5.];controller=ReactiveController(ControllerConfig(allow_lateral=False),clock=lambda:sim[0])
        depth=np.full((60,80),4.,dtype='f4')
        controller.compute(depth,5.)
        sim[0]=5.1;cmd=controller.compute(depth,5.1)
        self.assertEqual(cmd.state,'FORWARD')
        requested=map_command(cmd,Limits(horizontal_m_s=.2))
        self.assertAlmostEqual(requested.forward_m_s,.15)
        sim[0]=5.2;cmd=controller.compute(np.ones_like(depth),5.2)
        self.assertEqual(cmd.state,'BRAKE')
        self.assertEqual(map_command(cmd,Limits(horizontal_m_s=.2)),Velocity())
    def test_boundary_rejects_fresh_wall_receipt_but_old_sim_capture(self):
        async def check():
            now=time.monotonic();o=replace(self.observation(),now=now,sim_time=100.)
            s=Supervisor(lambda:o,lambda:False);s.step()
            sink=type('Sink',(),{'send':AsyncMock()})()
            b=CommandBoundary(sink,s,'cal',(6,8))
            e=replace(self.estimate(),received=now,processed=now)
            applied,why=await b.dispatch(Velocity(.15),e)
            self.assertEqual(applied,Velocity());self.assertEqual(why,'safety_supervisor')
            sink.send.assert_awaited_once_with(Velocity())
        asyncio.run(check())
    def test_normal_qualification_still_refuses_unqualified_model(self):
        with self.assertRaises(ValueError):
            validate_navigation_report(None,'da3','cal',{}, {})

if __name__=='__main__':unittest.main()
