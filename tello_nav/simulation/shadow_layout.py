"""Bound only demo-owned X11 windows; never alter unrelated application windows."""
import ctypes as C,time,os,subprocess
from types import SimpleNamespace
from .obstacle_live import owned_window

def place(pid,x,y,width,height):
 wid=owned_window(SimpleNamespace(pid=pid),set())
 if wid is None:return False
 lib=C.CDLL('libX11.so.6');lib.XOpenDisplay.restype=C.c_void_p;d=lib.XOpenDisplay(None)
 if not d:return False
 lib.XDefaultRootWindow.argtypes=[C.c_void_p];lib.XDefaultRootWindow.restype=C.c_ulong
 lib.XInternAtom.argtypes=[C.c_void_p,C.c_char_p,C.c_int];lib.XInternAtom.restype=C.c_ulong
 lib.XSendEvent.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_long,C.c_void_p]
 lib.XFlush.argtypes=[C.c_void_p];lib.XCloseDisplay.argtypes=[C.c_void_p]
 class Data(C.Union):_fields_=[('l',C.c_long*5),('b',C.c_char*20)]
 class Client(C.Structure):_fields_=[('type',C.c_int),('serial',C.c_ulong),('send_event',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('message_type',C.c_ulong),('format',C.c_int),('data',Data)]
 class Event(C.Union):_fields_=[('client',Client),('pad',C.c_long*24)]
 root=lib.XDefaultRootWindow(d)
 def atom(s):return lib.XInternAtom(d,s.encode(),0)
 def send(name,values):
  event=Event();e=event.client;e.type=33;e.display=d;e.window=int(wid,16);e.message_type=atom(name);e.format=32
  for i,v in enumerate(values):e.data.l[i]=v
  lib.XSendEvent(d,root,0,(1<<20)|(1<<19),C.byref(event));lib.XFlush(d)
 send('_NET_WM_STATE',[0,atom('_NET_WM_STATE_MAXIMIZED_VERT'),atom('_NET_WM_STATE_MAXIMIZED_HORZ'),1,0]);time.sleep(.2)
 send('_NET_MOVERESIZE_WINDOW',[(15<<8)|(1<<12),x,y,width,height]);lib.XCloseDisplay(d);return True

def arrange():
 from .demo import read,alive
 if not os.environ.get('DISPLAY'):return {}
 result={}
 for name,rect in [('gui',(20,70,1000,720)),('shadow',(1050,70,1280,720))]:
  rec=read(name)
  if alive(rec):
   try:result[name]=place(rec['pid'],*rect)
   except (OSError,subprocess.SubprocessError):result[name]=False
 return result
if __name__=='__main__':print(arrange())
