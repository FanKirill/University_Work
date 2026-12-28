"""Посмотреть, какие числа модель получила для одной фразы."""
import argparse
from gpt import encode, load_model, torch


@torch.no_grad()
def explain(model, vocab, prompt):
    # Превращаем каждое слово и точку в номер строки словаря.
    ids = encode(prompt, vocab)[-model.window:]
    if ids.numel() == 0:
        raise ValueError('Фраза должна содержать хотя бы один токен.')
    print('Ввод —', prompt)
    print('Коды токенов —', ids.tolist())
    positions = torch.arange(len(ids))
    words = model.token(ids)
    places = model.position(positions)
    x = words + places
    print('Последний токен —', vocab[ids[-1].item()])
    for name, vector in [('Токен', words[-1]), ('Позиция', places[-1]), ('Сумма', x[-1])]:
        print(name, ' '.join(f'{v:.4f}' for v in vector[:3]), '… (показаны 3 числа из 32)')
    # Добавляем размер группы. Здесь группа состоит из одной строки.
    x = x.unsqueeze(0)
    for i, block in enumerate(model.blocks, start=1):
        x = block(x)
        print('После блока', i, ' '.join(f'{v:.4f}' for v in x[0, -1, :3]), '…')
    logits = model.out(model.norm(x))[0, -1]
    # Проверяем, что разбор по шагам даёт тот же ответ, что и обычный вызов GPT.
    torch.testing.assert_close(logits, model(ids.unsqueeze(0))[0, -1])
    probs = logits.softmax(-1)
    print('Пять наиболее вероятных токенов')
    for index in probs.topk(5).indices.tolist():
        print(f'{vocab[index]:12}  логит {logits[index]:8.4f}  вероятность {100*probs[index]:7.3f} %')
    print('Сумма вероятностей всех токенов —', round(probs.sum().item(), 6))
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt')
    parser.add_argument('--last', action='store_true')
    args = parser.parse_args()
    network, dictionary = load_model('model.pt' if args.last else 'best.pt')
    if args.prompt:
        explain(network, dictionary, args.prompt)
    else:
        for location in ['вокзал', 'причал']:
            explain(network, dictionary, f'утром антон пришёл на {location}. через минуту появился белый')
