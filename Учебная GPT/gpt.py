"""Компактная GPT для учебных текстов о транспорте. Python 3.12 и PyTorch."""
import argparse
import itertools
import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
CONFIG = dict(width=32, heads=4, layers=2, window=16)
ROUTES = [('вокзал', 'поезд'), ('автостанцию', 'автобус'),
          ('аэродром', 'самолёт'), ('причал', 'катер')]


def corpus():
    times = ['утром', 'днём', 'вечером', 'ночью']
    names = ['антон', 'олег', 'иван', 'максим']
    colors = ['белый', 'синий', 'красный', 'зелёный']
    train, valid = [], []
    for i, j, k, m in itertools.product(range(4), repeat=4):
        place, vehicle = ROUTES[k]
        text = (f'{times[i]} {names[j]} пришёл на {place}. '
                f'через минуту появился {colors[m]} {vehicle}.')
        # Четыре сочетания времени и имени откладываются для проверки.
        (valid if i == j else train).append(text)
    assert not set(train).intersection(valid)
    return train, valid


def tokens(text):
    return re.findall(r'\w+|[^\w\s]', text.lower())


def encode(text, vocab):
    ids = {word: i for i, word in enumerate(vocab)}
    return torch.tensor([ids.get(t, 0) for t in tokens(text)], dtype=torch.long)


class Attention(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.size = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width)
        mask = torch.ones(window, window, dtype=torch.bool).triu(1)
        self.register_buffer('mask', mask)

    def forward(self, x):
        b, t, d = x.shape
        def split(z):
            return z.reshape(b, t, self.heads, self.size).transpose(1, 2)
        q, k, v = map(split, self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-2, -1) / self.size**0.5
        scores = scores.masked_fill(self.mask[:t, :t], float('-inf'))
        weights = scores.softmax(dim=-1)
        merged = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(merged)


class Block(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads, window)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, words, width, heads, layers, window):
        super().__init__()
        self.window = window
        self.token = nn.Embedding(words, width)
        self.position = nn.Embedding(window, width)
        self.blocks = nn.Sequential(*(Block(width, heads, window) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, words, bias=False)

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(pos)
        return self.out(self.norm(self.blocks(x)))


def loss(model, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


@torch.no_grad()
def generate(model, vocab, prompt, limit):
    seq = encode(prompt, vocab).unsqueeze(0)
    if seq.numel() == 0 or limit < 0:
        raise ValueError('Нужны начальная фраза и неотрицательная длина.')
    result = []
    for _ in range(limit):
        logits = model(seq[:, -model.window:])
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        seq = torch.cat((seq, next_id), dim=1)
        word = vocab[next_id.item()]
        if word == '<end>':
            break
        result.append(word)
    return ' '.join(result).replace(' .', '.')


def load_model(filename='model.pt'):
    saved = torch.load(ROOT / filename, map_location='cpu', weights_only=True)
    vocab = saved['vocab']
    model = GPT(len(vocab), **saved['config'])
    model.load_state_dict(saved['weights'])
    return model.eval(), vocab


def train_model():
    torch.manual_seed(42)
    train, valid = corpus()
    vocab = ['<unk>', '<end>'] + sorted(set(tokens(' '.join(train))))

    def pack(rows):
        return torch.stack([torch.cat((encode(s, vocab), torch.tensor([1]))) for s in rows])

    tr, va = pack(train), pack(valid)
    model = GPT(len(vocab), **CONFIG)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    prompts = ['утром антон пришёл на ' + place + '. через минуту появился белый'
               for place, _ in ROUTES] + ['утром антон', 'утром антон пришёл на вокзал.',
                                          'антон пришёл на вокзал. через минуту появился белый',
                                          'утром антон пришёл на рынок. через минуту появился белый']
    report = dict(params=sum(p.numel() for p in model.parameters()), vocab=vocab,
                  shape=list(tr.shape), history=[], samples={}, torch=str(torch.__version__))

    @torch.no_grad()
    def metrics(epoch):
        model.eval()
        logits = model(va[:, :-1])
        guesses = logits.argmax(-1)
        correct = guesses.eq(va[:, 1:])
        report['history'].append([epoch, loss(model, tr).item(), loss(model, va).item(),
                                  correct.sum().item(), correct[:, 9].sum().item()])
        if report['history'][-1][2] == min(row[2] for row in report['history']):
            report['best'] = epoch
            torch.save(dict(weights=model.state_dict(), config=CONFIG, vocab=vocab), ROOT / 'best.pt')
        if epoch in (0, 5, 7, 30):
            # В каждой строке проверяется только прогноз названия транспорта.
            prefix = va[:, :10]
            hidden = prefix.clone()
            hidden[:, 4] = vocab.index('<unk>')
            probes = [prefix, hidden, prefix[:, 1:]]
            hits = [(model(x)[:, -1].argmax(-1) == va[:, 10]).sum().item() for x in probes]
            report.setdefault('probes', {})[epoch] = hits
            by_pos = F.cross_entropy(logits.transpose(1, 2), va[:, 1:], reduction='none')
            report.setdefault('by_position', {})[epoch] = by_pos.mean(0).tolist()
            report['samples'][epoch] = {s:generate(model, vocab, s, 12) for s in prompts}

    @torch.no_grad()
    def mask_test():
        two = tr[:1, :5].repeat(2, 1)
        two[1, 3] = vocab.index('поезд')
        logits = model(two)
        return (logits[0, :3] - logits[1, :3]).abs().max().item()

    report['mask_before'] = mask_test()
    metrics(0)
    for epoch in range(1, 31):
        model.train()
        for ids in torch.randperm(len(tr)).split(16):
            opt.zero_grad()
            error = loss(model, tr[ids])
            error.backward()
            opt.step()
        metrics(epoch)
    report['mask_after'] = mask_test()
    torch.save(dict(weights=model.state_dict(), config=CONFIG, vocab=vocab), ROOT / 'model.pt')
    restored, _ = load_model()
    with torch.no_grad():
        report['reload'] = (restored(va[:, :-1])-model(va[:, :-1])).abs().max().item()
    assert report['mask_before'] == report['mask_after'] == report['reload'] == 0
    for name, rows in [('train',train),('valid',valid)]:
        (ROOT / (name+'.txt')).write_text('\n'.join(rows), encoding='utf-8')
    (ROOT / 'results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(report['history'][-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--prompt', default='утром антон пришёл на вокзал.')
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--best', action='store_true')
    args = parser.parse_args()
    if args.train:
        train_model()
    else:
        network, words = load_model('best.pt' if args.best else 'model.pt')
        print(args.prompt, generate(network, words, args.prompt, args.limit))
