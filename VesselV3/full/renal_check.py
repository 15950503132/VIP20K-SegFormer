import cv2,glob,numpy as np
for k in ['PMC6397929','PMC11551323']:
 imgs=sorted(glob.glob('nephrectomy/'+k+'*.jpg'))
 if imgs:cv2.imwrite('nephrectomy/'+k+'_sheet.png',np.vstack([cv2.resize(cv2.imread(f),(520,210)) for f in imgs]))
