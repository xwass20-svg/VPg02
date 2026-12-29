# VPg02

Домашнее задание: эмбеддинги фраз про архитектурные стили и семантический поиск в Pinecone.

Проект хранит 100 фраз как векторы в индексе `vpg02-vectors`. Эмбеддинги считаются через ProxyAPI моделью `openai/text-embedding-3-small`.

## Установка

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Заполните в `.env` ключи `PROXY_API_KEY` и `PINECONE_API_KEY`. Файл `.env` в репозиторий не входит.

## Запуск

Проверка эмбеддингов:

```powershell
python test.py
```

Запись 100 фраз в Pinecone и поиск по смыслу:

```powershell
python search.py
```

`search.py` печатает ID и тексты ближайших фраз для пяти запросов.
