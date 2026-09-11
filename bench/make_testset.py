"""
Генератор набора тестовых аудиодорожек с ИЗВЕСТНЫМ эталонным текстом.

Зачем: до сих пор метод проверялся на единственной реальной записи
(`data/test.wav`, персидский, 30 с), у которой нет эталонной расшифровки — на
ней нельзя посчитать WER, и она не покрывает случаи, прямо отмеченные в
`index.md` как непроверенные: другие языки оригинала, записи длиннее
минуты, речь нескольких дикторов подряд. Живой эфир поймать не удалось
(тюнер приёмника не покрывает AM СВ/КВ, см. `recordings/README.md`), а без
эталонного текста любая пойманная запись всё равно годится только для
качественной оценки.

Поэтому набор строится контролируемо: чистая речь синтезируется из
заранее заданных текстов (edge-tts), затем прогоняется через симулятор
AM-канала (`am_channel_sim.py`) с замираниями, повторами фраз и провалами
сигнала. На выходе — пары «чистый эталон / деградированная запись» и
manifest с точным текстом, по которому считается WER.

Запуск:
  python bench/make_testset.py           # весь набор в data/testdata/
  python make_testset.py --only atc_ru   # одну дорожку
  python make_testset.py --snr-db 3 --seed 5

Оба рабочих окружения подходят (зависимости — edge-tts, PyAV, NumPy):
  python make_testset.py
  D:\\radio\\python.exe make_testset.py
"""

import argparse
import asyncio
import json
import os
import sys

# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import edge_tts  # noqa: E402

from nir.am_channel_sim import read_audio, simulate_am_channel, write_wav  # noqa: E402

# Тексты подобраны под предметную область (радиообмен: авиация, флот,
# метео, аварийная связь) — это и есть содержание, ради которого метод
# создавался, а не произвольная художественная речь.
TRACKS = {
    "atc_ru": {
        "voice": "ru-RU-DmitryNeural",
        "language": "ru",
        "description": "Русскоязычный авиационный радиообмен, диспетчер — борт.",
        "text": (
            "Внимание, борт семь четыре пять, диспетчер круга на связи. "
            "Занимайте эшелон три тысячи метров, курс двести семьдесят. "
            "Ветер у земли двести градусов, семь метров в секунду, порывы до двенадцати. "
            "Видимость четыре километра, нижняя граница облачности триста метров. "
            "Полоса свободна, посадку разрешаю, доложите проход дальнего привода."
        ),
    },
    "marine_ru": {
        "voice": "ru-RU-SvetlanaNeural",
        "language": "ru",
        "description": "Судовое сообщение и метеосводка, женский голос.",
        "text": (
            "Всем судам в северном районе, передаёт береговая радиостанция. "
            "Штормовое предупреждение остаётся в силе до восемнадцати часов. "
            "Высота волны до трёх метров, ветер северо-западный, усиление к вечеру. "
            "Судам малого водоизмещения выход из порта не рекомендован. "
            "Следующая передача через один час на этой же частоте."
        ),
    },
    "atc_en": {
        "voice": "en-US-GuyNeural",
        "language": "en",
        "description": "Англоязычный радиообмен — проверка неродного для конвейера языка.",
        "text": (
            "Tower, this is flight two one four, requesting descent clearance. "
            "Surface wind is two zero zero degrees at seven knots, gusting fifteen. "
            "Visibility four kilometres, cloud base three hundred metres. "
            "Runway two seven is clear, you are cleared to land. "
            "Report passing the outer marker and switch to ground frequency."
        ),
    },
    "long_ru": {
        "voice": "ru-RU-DmitryNeural",
        "language": "ru",
        "description": "Длинная запись (>1 мин) — случай, прямо отмеченный в index.md как непроверенный.",
        "text": (
            "Передаём сводку обстановки за истекшие сутки. "
            "В районе северного побережья сохраняется сложная метеорологическая обстановка. "
            "Ветер северо-западный, от семи до двенадцати метров в секунду, местами порывы до восемнадцати. "
            "Высота волны в открытом море достигает трёх с половиной метров. "
            "Видимость от двух до пяти километров, в полосе осадков менее километра. "
            "Температура воздуха от четырёх до восьми градусов тепла. "
            "Всем судам рекомендовано держаться прибрежных маршрутов и поддерживать непрерывное радионаблюдение. "
            "Аварийная частота прослушивается круглосуточно. "
            "Судам, следующим в северном направлении, надлежит доложить о своём положении при подходе к траверзу маяка. "
            "Плановая передача метеосводки состоится через три часа. "
            "Береговым постам продолжать наблюдение и докладывать об изменении обстановки немедленно. "
            "На этом передача окончена, всем счастливого плавания."
        ),
    },
}

DEFAULT_SNR_DB = 6.0
DEFAULT_SEED = 11
# Одно событие глубокого замирания примерно на каждые 20 секунд записи.
# Каждое событие «съедает» около 6 секунд (2с самого провала плюс по 2.2с
# тишины с каждой стороны — иначе Whisper не разбивает речь на сегменты и
# артефакт зацикливания не воспроизводится). Фиксированные три события,
# как было сначала, на 22-секундной дорожке уничтожали почти всю речь:
# распознавалось меньше 20% записи, и оценивать на такой дорожке было
# уже нечего.
SECONDS_PER_FADING_EVENT = 20.0


async def synth(text: str, voice: str, path: str) -> None:
    """Синтез чистого эталона. Сохраняем как mp3 (нативный формат edge-tts),
    а в WAV перегоняем уже после декодирования — чтобы не терять качество
    на промежуточном перекодировании."""
    await edge_tts.Communicate(text, voice).save(path)


def build_track(name: str, spec: dict, out_dir: str, snr_db: float,
                seed: int, n_events=None, repeat_prob: float = 0.7) -> dict:
    clean_mp3 = os.path.join(out_dir, f"{name}_clean.mp3")
    clean_wav = os.path.join(out_dir, f"{name}_clean.wav")
    am_wav = os.path.join(out_dir, f"{name}_am.wav")

    asyncio.run(synth(spec["text"], spec["voice"], clean_mp3))
    audio, sr = read_audio(clean_mp3)
    write_wav(clean_wav, audio, sr)

    # Число событий замирания пропорционально длине записи (см. комментарий
    # к SECONDS_PER_FADING_EVENT); --n-events позволяет задать его вручную.
    duration = len(audio) / sr
    events = n_events if n_events else max(1, int(duration // SECONDS_PER_FADING_EVENT))
    noisy = simulate_am_channel(audio, sr, snr_db=snr_db, n_events=events,
                                repeat_prob=repeat_prob, seed=seed)
    write_wav(am_wav, noisy, sr)
    os.remove(clean_mp3)

    return {
        "name": name,
        "language": spec["language"],
        "voice": spec["voice"],
        "description": spec["description"],
        "reference_text": spec["text"],
        "clean_wav": os.path.basename(clean_wav),
        "am_wav": os.path.basename(am_wav),
        "duration_s": round(duration, 1),
        "sample_rate": sr,
        "snr_db": snr_db,
        "fading_events": events,
        "repeat_prob": repeat_prob,
        "seed": seed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out-dir", default=os.path.join(ROOT, "data", "testdata"))
    ap.add_argument("--only", help="собрать только одну дорожку по имени")
    ap.add_argument("--snr-db", type=float, default=DEFAULT_SNR_DB)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-events", type=int, default=None,
                    help="число событий глубокого замирания на дорожку "
                    "(по умолчанию — по одному на каждые %d с записи)" % SECONDS_PER_FADING_EVENT)
    ap.add_argument("--repeat-prob", type=float, default=0.7,
                    help="доля замираний, дающих ПОВТОР фразы (целевой AM-артефакт); "
                    "остальные дают провал сигнала")
    args = ap.parse_args()

    tracks = TRACKS if not args.only else {args.only: TRACKS[args.only]}
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = []
    for name, spec in tracks.items():
        print(f"[{name}] синтез ({spec['voice']}) и деградация канала...")
        entry = build_track(name, spec, args.out_dir, args.snr_db, args.seed,
                            args.n_events, args.repeat_prob)
        manifest.append(entry)
        print(f"[{name}] {entry['duration_s']}с, {entry['fading_events']} замираний "
              f"-> {entry['am_wav']}")

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    # При сборке одной дорожки не затираем остальные записи манифеста.
    if args.only and os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            existing = [e for e in json.load(f)["tracks"] if e["name"] != args.only]
        manifest = existing + manifest

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"tracks": sorted(manifest, key=lambda e: e["name"])}, f,
                  ensure_ascii=False, indent=2)
    print(f"\nМанифест с эталонными текстами: {manifest_path}")


if __name__ == "__main__":
    main()
