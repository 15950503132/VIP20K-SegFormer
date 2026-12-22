import cv2,os,sys,numpy as np,torch,json
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D);sys.path.insert(0,str(D/"win"))
if (D/'win/pywin32_system32').exists():dll=os.add_dll_directory(str(D/'win/pywin32_system32'))
from sam2.build_sam import build_sam2_video_predictor
torch.set_num_threads(3);cv2.setNumThreads(1)
def extract():
 cap=cv2.VideoCapture('../../renal/mmc1.mp4');fps=cap.get(5)
 lo=round(149*fps);cap.set(1,lo)
 Path('frames').mkdir(exist_ok=True)
 ids=[]
 for j in range(lo,round(183*fps)):
    ok,x=cap.read();assert ok
    if (j-lo)%3:continue
    cv2.imwrite(f'frames/{len(ids):05}.jpg',cv2.resize(x[4:556,144:1136],(640,356),interpolation=3),[1,96])
    ids.append(j)
 Path('ids.json').write_text(json.dumps(ids))
 return ids
@torch.inference_mode()
def run():
 ids=extract()
 p=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml','sam2.1_hiera_tiny.pt',apply_postprocessing=False)
 Path('tracks').mkdir(exist_ok=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
    state=p.init_state('frames',offload_video_to_cpu=True,offload_state_to_cpu=True)
    for t,box,xy,labels in [(151,[110,15,492,278],[[192,185],[295,132],[324,205],[326,320],[49,164],[485,142]],[1,1,1,0,0,0]),(180,[78,110,398,285],[[172,203],[279,183],[216,91],[290,318],[456,193]],[1,1,0,0,0])]:
        idx=np.argmin(abs(np.asarray(ids)/29.97003-t)).item()
        p.add_new_points_or_box(state,idx,1,points=np.array(xy),labels=np.array(labels),box=np.array(box))
    for reverse in [False,True]:
        for i,_,logits in p.propagate_in_video(state,reverse=reverse):
            mask=(logits[0,0]>0).byte().cpu().numpy()
            cv2.imwrite(f'tracks/{i:05}.png',mask)
 print('done',len(ids))
if __name__=='__main__':run()
