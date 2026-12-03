"""One-way best-effort active telemetry; no inference or command interface."""
import json,queue,threading
from pathlib import Path
class ActiveFeed:
 def __init__(self,path):
  self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.queue=queue.Queue(1);self.closed=False
  self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
 def publish(self,record):
  try:self.queue.put_nowait(record)
  except queue.Full:
   try:self.queue.get_nowait()
   except queue.Empty:pass
   try:self.queue.put_nowait(record)
   except queue.Full:pass
 def _write(self):
  while not self.closed or not self.queue.empty():
   try:r=self.queue.get(timeout=.1)
   except queue.Empty:continue
   try:
    tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(self.path)
   except (OSError,ValueError):pass  # Monitoring must never block control.
 def close(self):self.closed=True;self.thread.join(timeout=.5)

def active_loop_late(now,previous,limit):
 import math
 return not (math.isfinite(now) and math.isfinite(previous) and 0<=now-previous<=limit)
