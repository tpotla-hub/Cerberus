Synthetic OTRF-style fixtures (not real data). `conftest.py` zips `events.json` into a temp
dataset folder next to `metadata.yaml`, the way the downloader lays out real datasets.

events.json has 6 valid events, one blank line and two bad lines (text and a JSON array).
