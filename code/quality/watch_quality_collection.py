#!/usr/bin/env python3
"""Export durable results after the collector completes or stops with errors."""
import json,sqlite3,sys,time
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parent))
import poe_quality_collection as runner
runner.save_config(); idle_since=None
while True:
 with runner.conn() as c: counts=dict(c.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall())
 inflight=counts.get('in_flight',0);pending=counts.get('pending',0);errors=sum(v for k,v in counts.items() if k not in ('success','pending','in_flight'))
 now=datetime.now(timezone.utc).isoformat();status={'updated_at':now,'counts':counts,'complete':pending==0 and inflight==0 and errors==0,'errors':errors}
 (runner.OUT/'live_status.tmp').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n'); (runner.OUT/'live_status.tmp').replace(runner.OUT/'live_status.json')
 if inflight==0 and (pending==0 or errors>0):
  runner.export();print('collector finished or halted:',counts,flush=True);break
 time.sleep(15)
