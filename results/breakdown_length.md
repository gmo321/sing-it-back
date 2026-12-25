# Metrics by melody length (notes in the couplet)

## Couplets

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 201 | 153 | 114 | 32 |
| Plain | 201 | 153 | 114 | 32 |
| Decoding-time | 201 | 153 | 114 | 32 |
| Training-time | 201 | 153 | 114 | 32 |
| Both | 201 | 153 | 114 | 32 |
| Note–lyric pair | 201 | 153 | 114 | 32 |
| Prompted LLM | 201 | 153 | 114 | 32 |

## Syllable-count accuracy (%)

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 100.0 | 100.0 | 100.0 | 100.0 |
| Plain | 18.2 | 15.0 | 7.5 | 6.2 |
| Decoding-time | 100.0 | 100.0 | 100.0 | 100.0 |
| Training-time | 81.3 | 76.5 | 68.9 | 64.1 |
| Both | 100.0 | 100.0 | 100.0 | 100.0 |
| Note–lyric pair | 85.3 | 83.0 | 81.6 | 78.1 |
| Prompted LLM | 22.1 | 25.2 | 22.8 | 7.8 |

## Syllable-count MAE

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 0.00 | 0.00 | 0.00 | 0.00 |
| Plain | 1.87 | 2.01 | 2.48 | 3.41 |
| Decoding-time | 0.00 | 0.00 | 0.00 | 0.00 |
| Training-time | 0.20 | 0.24 | 0.34 | 0.39 |
| Both | 0.00 | 0.00 | 0.00 | 0.00 |
| Note–lyric pair | 0.16 | 0.18 | 0.20 | 0.25 |
| Prompted LLM | 1.40 | 1.26 | 1.35 | 2.06 |

## LSR: long notes on stressed syllables (%)

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 49.0 | 51.5 | 49.5 | 50.3 |
| Plain | 39.2 | 40.9 | 40.8 | 47.7 |
| Decoding-time | 81.1 | 80.1 | 79.8 | 86.3 |
| Training-time | 57.7 | 53.5 | 48.9 | 49.7 |
| Both | 92.1 | 89.8 | 87.5 | 88.9 |
| Note–lyric pair | 47.8 | 40.5 | 40.0 | 44.0 |
| Prompted LLM | 52.6 | 50.7 | 53.6 | 46.6 |

## BR: pauses at word boundaries (%)

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 86.3 | 80.9 | 80.4 | 86.6 |
| Plain | 84.1 | 80.9 | 79.8 | 80.4 |
| Decoding-time | 100.0 | 100.0 | 100.0 | 100.0 |
| Training-time | 79.5 | 84.6 | 82.2 | 85.0 |
| Both | 100.0 | 100.0 | 100.0 | 100.0 |
| Note–lyric pair | 84.6 | 83.3 | 83.1 | 84.6 |
| Prompted LLM | 83.0 | 78.2 | 82.3 | 75.0 |

## Perplexity (median)

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 455.1 | 269.0 | 168.8 | 154.7 |
| Plain | 123.2 | 149.3 | 124.0 | 118.9 |
| Decoding-time | 296.7 | 144.3 | 110.2 | 75.6 |
| Training-time | 307.2 | 146.6 | 87.1 | 92.3 |
| Both | 389.0 | 153.8 | 107.5 | 85.6 |
| Note–lyric pair | 270.3 | 124.7 | 82.7 | 63.2 |
| Prompted LLM | 308.7 | 269.1 | 215.9 | 173.0 |

## Keyword coverage (%)

| System | <=10 | 11-13 | 14-16 | >=17 |
|---|---:|---:|---:|---:|
| Gold (reference) | 100.0 | 100.0 | 100.0 | 100.0 |
| Plain | 93.8 | 94.4 | 94.7 | 95.3 |
| Decoding-time | 90.8 | 84.0 | 89.0 | 89.1 |
| Training-time | 96.0 | 92.8 | 92.5 | 82.8 |
| Both | 91.8 | 89.5 | 87.3 | 89.1 |
| Note–lyric pair | 96.3 | 93.1 | 94.3 | 90.6 |
| Prompted LLM | 90.3 | 90.2 | 88.6 | 93.8 |
