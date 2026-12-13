import io,tempfile
from pathlib import Path
from PIL import Image,ImageDraw
from acquire import acquire,rgb

def fixture():
 im=Image.new('RGB',(140,40),'white');ImageDraw.Draw(im).text((20,10),'recognition test',fill='black');b=io.BytesIO();im.save(b,format='PNG');return im,b.getvalue()
def run():
 im,b=fixture();r=dict(id='x',group='g',source='hiertext_train',partition='train',bucket='word',gt='recognition',gt_raw='recognition',expected_size=[140,40],bbox=[0,0,140,40]);ref={'crop':[],'source':[]}
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp);a=acquire([r],ref,p/'pass',[(r,b)],[]);assert a['status']=='P2_PIXEL_PILOT_COMPLETE' and a['observations']==2
  a=acquire([r],{'crop':[rgb(im)],'source':[]},p/'overlap',[(r,b)],[]);assert a['accepted_base']==0 and a['issues']==1
  a=acquire([r],ref,p/'missing',[],[]);assert a['status']=='P2_PIXEL_PILOT_INCOMPLETE' and a['issues']==1
 print('P2_ACQUIRE_FIXTURES_PASS')
if __name__=='__main__':run()
