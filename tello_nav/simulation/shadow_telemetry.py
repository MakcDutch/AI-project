"""Read-only local PX4 listener polling. No MAVSDK control or UDP port ownership."""
import math,re,subprocess,time
from pathlib import Path

def fields(text):
 result={}
 for key in ('x','y','z','vx','vy','vz','timestamp','timestamp_sample'):
  match=re.search(r'^\s*'+key+r':\s*([-+\d.eE]+)',text,re.M)
  if match:
   value=float(match[1]);result[key]=value if math.isfinite(value) else None
 return result

class TelemetryPoller:
 def __init__(self,root,pid):
  import threading
  self.root=Path(root);self.pid=pid;self.latest=dict(status='connecting');self.closed=threading.Event()
  self.thread=threading.Thread(target=self._poll,daemon=True);self.thread.start()
 def _poll(self):
  status={};last_status=0.;last_sample=None;advanced_at=time.monotonic()
  while not self.closed.is_set():
   try:
    expected=(self.root/'build/px4_sitl_default/bin/px4').resolve()
    if Path(f'/proc/{self.pid}/exe').resolve()!=expected:raise RuntimeError('prepared SITL PID identity mismatch')
    base=self.root/'build/px4_sitl_default/bin'
    data=subprocess.check_output([str(base/'px4-listener'),'vehicle_local_position','-n','1'],text=True,timeout=2)
    now=time.monotonic();f=fields(data)
    if not all(f.get(k) is not None for k in ('x','y','z','vx','vy','vz')):raise RuntimeError('incomplete local-position telemetry')
    if now-last_status>1:
     raw=subprocess.check_output([str(base/'px4-commander'),'status'],text=True,timeout=2)
     armed='[commander] Armed' in raw;disarmed='[commander] Disarmed' in raw
     if not (armed or disarmed):raise RuntimeError('unknown arming state')
     mode=re.search(r'navigation mode: ([^\n]+)',raw)
     status=dict(armed=armed,flight_mode=mode[1] if mode else None,arming_received_wall=now);last_status=now
    if f.get('timestamp')!=last_sample:last_sample=f.get('timestamp');advanced_at=time.monotonic()
    self.latest=dict(status='connected' if time.monotonic()-advanced_at<=.5 else 'stale',received_wall=time.monotonic(),PX4_timestamp_us=f.get('timestamp'),
      position_NED_m={k:f[k] for k in ('x','y','z')},velocity_NED_m_s={k:f[k] for k in ('vx','vy','vz')},
      speed_m_s=math.hypot(f['vx'],f['vy']),**status)
   except Exception as exc:self.latest=dict(status='disconnected',error=str(exc),received_wall=time.monotonic())
   self.closed.wait(.2)
 def close(self):self.closed.set();self.thread.join(timeout=.5)
