import base64,hashlib,json,os
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
def pack(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def oaep():return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=b'thesis-sealed-colab-v1')
def seal(pub,meta,rows):
    key=AESGCM.generate_key(bit_length=256);nonce=os.urandom(12)
    aad=pack(meta);ct=AESGCM(key).encrypt(nonce,pack(rows),aad)
    b64=lambda b:base64.b64encode(b).decode()
    return pack({'meta':meta,'wrapped':b64(pub.encrypt(key,oaep())),'nonce':b64(nonce),'cipher':b64(ct)})
def unlock(priv,raw,meta):
    v=json.loads(raw)
    if v['meta']!=meta:raise ValueError('manifest mismatch')
    dec=lambda k:base64.b64decode(v[k],validate=True)
    return json.loads(AESGCM(priv.decrypt(dec('wrapped'),oaep())).decrypt(dec('nonce'),dec('cipher'),pack(meta)))
