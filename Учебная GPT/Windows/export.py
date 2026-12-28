"""Экспорт словаря и параметров двух обученных версий в ресурс программы."""
from pathlib import Path
import struct
import torch

root = Path(__file__).resolve().parent
models = root if (root/'best.pt').exists() else root.parent
with (root/'weights.bin').open('wb') as out:
    for name in ['best.pt', 'model.pt']:
        state = torch.load(models/name, weights_only=True, map_location='cpu')
        assert state['config']==dict(width=32, heads=4, layers=2, window=16)
        assert len(state['vocab'])==28
        for word in state['vocab']:
            b = word.encode('utf-8')
            out.write(struct.pack('<i',len(b))+b)
        keys = ['token.weight', 'position.weight']
        for i in range(2):
            keys.extend('blocks.'+str(i)+'.'+k for k in [
                'norm1.weight','norm1.bias','attn.qkv.weight','attn.out.weight','attn.out.bias',
                'norm2.weight','norm2.bias','ff.0.weight','ff.0.bias','ff.2.weight','ff.2.bias'])
        keys.extend(['norm.weight','norm.bias','out.weight'])
        floats = torch.cat([state['weights'][k].flatten() for k in keys]).tolist()
        assert len(floats)==27584
        out.write(struct.pack('<27584f', *floats))
