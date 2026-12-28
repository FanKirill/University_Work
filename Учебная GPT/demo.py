"""Диалог в консоли. Использует функции и веса исходной курсовой работы."""
from gpt import load_model, generate, tokens


def main():
    model, vocab = load_model("best.pt")
    print("Учебная GPT · модель после 7 эпох")
    print("Пример ввода — утром антон пришёл на вокзал.")
    print("Для выхода нажмите Enter в пустой строке.")
    while True:
        try:
            prompt = input("\nНачало фразы > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            break
        unknown = list(dict.fromkeys(t for t in tokens(prompt) if t not in vocab))
        if unknown:
            print("Вне словаря — " + ", ".join(unknown) + ". Вместо них использован код 0.")
        if len(tokens(prompt)) > model.window:
            print(f"Для прогноза взяты последние {model.window} токенов.")
        ending = generate(model, vocab, prompt, 12)
        print("Продолжение > " + (ending or "(сразу выбран конец текста)"))


if __name__ == "__main__":
    main()
