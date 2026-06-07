Конечно! Вот готовый README.md, который ты можешь просто скопировать и вставить:

```markdown
# Seq2Seq Neural Machine Translation (English → Russian)

Нейронный машинный перевод с английского на русский язык на архитектуре **Seq2Seq + Attention**.

## 🚀 Быстрый старт

### 1. Установка зависимостей
```bash
pip install pandas nltk numpy torch transformers
python -c "import nltk; nltk.download('punkt')"
```

### 2. Запуск обучения
```python
python train.py
```

## 📁 Структура данных

Файл `train-00000-of-00001.parquet` должен содержать колонку `translation`:

```python
{
    "translation": {
        "en": "Hello world",
        "ru": "Привет мир"
    }
}
```

## ⚙️ Параметры модели

| Параметр | Значение |
|----------|----------|
| Размер эмбеддинга | 256 |
| Скрытое состояние | 512 |
| Слои GRU | 2 |
| Dropout | 0.3 |
| Макс. длина | 128 |
| Teacher forcing | 0.5 |
| Batch size | 32 |
| Эпохи | 10 |
| Learning rate | 0.001 |

## 📊 Предобработка

- Английский текст → **PorterStemmer**
- Русский текст → **SnowballStemmer**
- Добавление токенов `<SOS>` и `<EOS>`
- Токенизация через `bert-base-multilingual-cased`

## 🧠 Архитектура

```
Encoder (BiGRU) → Attention → Decoder (GRU) → Output
```

- **Encoder**: двунаправленный GRU, объединяет скрытые состояния
- **Attention**: Luong-style concat attention
- **Decoder**: GRU с контекстным вектором внимания

## 💻 Использование

### Перевод
```python
result = translate("Hello, how are you?")
print(result)  # Привет, как ты?
```

### Обучение на своих данных
```python
# Подготовка
df_stem['eng'] = df['translation'].apply(lambda x: stem(x['en'], 'en'))
df_stem['ru'] = df['translation'].apply(lambda x: stem(x['ru'], 'ru'))

# Обучение
dataset = TranslationDataset(df_stem, tokenizer)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

for epoch in range(10):
    loss = train(model, dataloader, optimizer, criterion)
    print(f"Epoch {epoch}: {loss:.4f}")
```

## 💾 Сохранение модели

Лучшая модель автосохраняется как `best_model.pt`

Загрузка модели:
```python
model.load_state_dict(torch.load('best_model.pt'))
model.to(device)
```

## 🖥️ Требования

- Python 3.7+
- CUDA (опционально, для GPU)
- 8GB RAM (минимум)
- 4GB VRAM для GPU

## 📝 Основные компоненты

| Компонент | Файл | Описание |
|-----------|------|----------|
| `Encoder` | train.py | Кодирует входной текст |
| `Decoder` | train.py | Генерирует перевод |
| `Attention` | train.py | Механизм внимания |
| `TranslationDataset` | train.py | Загрузчик данных |

## ⚠️ Возможные проблемы

1. **Ошибка с nltk punkt** → запусти `nltk.download('punkt')`
2. **Не хватает памяти** → уменьши `BATCH_SIZE` до 16 или 8
3. **Нет файла parquet** → укажи правильный путь в `pd.read_parquet()`

## 🔧 Настройка путей

Измени путь к данным в скрипте:
```python
df = pd.read_parquet('/home/admin/Documents/projects/model/train-00000-of-00001.parquet')
# замени на свой путь
```

## 📄 Лицензия

MIT
```

Просто скопируй этот текст в файл `README.md` и всё будет работать! 👌
