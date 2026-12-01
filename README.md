# Chinese Translator App

A desktop app (Python / tkinter) for learning and translating Chinese.

## Features
- Handwrite Chinese characters with the mouse (Traditional or Simplified) and pick from recognition candidates
- Mandarin pinyin and Cantonese Jyutping for every character, word and phrase
- English meanings (CC-CEDICT) and Google-Translate-style phrase / sentence translation
- English → Chinese lookup with *Words* and *Phrases & sentences* tabs
- Image → text (OCR) for pasted or opened images
- Cantonese and Mandarin audio (Edge neural voices)
- Copy / paste, Google search and Google Translate links, searchable history with delete buttons

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ocr.txt   # optional: offline OCR
python "Chinese Translator V1.py"
```

## Build a Windows .exe
```
pyinstaller --noconfirm --clean --onefile --windowed --icon "app_icon.ico" --add-data "app_icon.ico;." --name "Chinese Translator App" --collect-all opencc --collect-all jieba --collect-all pypinyin --collect-all ToJyutping --collect-all edge_tts --collect-all certifi --collect-all deep_translator "Chinese Translator V1.py"
```

## Notes
- Needs an internet connection for handwriting recognition, translation and audio.
- Handwriting recognition and translation use unofficial Google web endpoints, which may change or stop working.
- Dictionary data: [CC-CEDICT](https://cc-cedict.org/) (CC BY-SA 4.0).
