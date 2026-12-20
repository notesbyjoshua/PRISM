from freeze import *
from concurrent.futures import ThreadPoolExecutor
h=json.load(open(D/'before.json'))
with ThreadPoolExecutor(8) as pool:
 changed=[p for p,v in zip(h,pool.map(sha,h)) if h[p]!=v]
dump('protection',dict(previous_files=len(h),changed=changed,diff=git('diff','--stat'),status=git('status','--short')))
assert not changed
