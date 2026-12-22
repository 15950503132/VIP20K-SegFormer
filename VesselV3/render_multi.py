from joint import *
from PIL import ImageDraw,ImageFont
folder=base/'multi'
m=model()
m.load_state_dict(torch.load(folder/'epoch3.pt',weights_only=True,map_location='cpu'))
m.eval()
paths=json.loads((folder/'split.json').read_text())['atlas_holdout']
im=Image.new('RGB',(1200,984),'#112034')
d=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
for x,t,c in [(10,'输入帧','white'),(410,'ATLAS 标注','white'),(810,'V3 实验预测','white'),(970,'动脉','#ff6868'),(1050,'静脉','#6ba9ff'),(1120,'重叠','#e5aaff')]:d.text((x,12),t,fill=c,font=font)
for j,i in enumerate([0,28,56,84]):
    p=root/paths[i]
    x,y=stack([load(p)])
    with torch.no_grad(),torch.autocast('cuda'):pred=m(x)[0,:,::2,::2]>0
    gt=torch.stack([y[0]==2,y[0]==3])
    img=np.array(Image.open(p.parent.parent/'images'/p.with_suffix('.jpg').name).convert('RGB'))
    for k,mask in enumerate([None,gt,pred]):
        arr=img.copy()
        if mask is not None:
            lab=cv2.resize((mask[0].byte()+2*mask[1].byte()).cpu().numpy(),(arr.shape[1],arr.shape[0]),interpolation=0)
            for l,c in enumerate([[30,120,255],[255,40,40],[208,92,255]],1):
                arr[lab==l]=arr[lab==l]*.32+np.array(c)*.68
        im.paste(Image.fromarray(arr).resize((396,223)),(2+k*400,50+j*232))
    d.text((8,54+j*232),p.stem,fill='white',font=font,stroke_width=1,stroke_fill='black')
im.save(folder/'comparison.jpg',quality=92)
im.resize((720,590)).save(folder/'thumb.jpg')
