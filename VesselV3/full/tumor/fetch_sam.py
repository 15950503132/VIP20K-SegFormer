import hashlib, urllib.request
from pathlib import Path
p=Path(__file__).with_name('sam2.1_hiera_tiny.pt')
data=urllib.request.urlopen('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt',timeout=120).read()
if hashlib.sha256(data).hexdigest() != '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69':
    raise ValueError('Unexpected SHA256')
p.write_bytes(data)
