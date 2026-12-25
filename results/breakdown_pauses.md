# Metrics by number of pauses

## Couplets

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 160 | 108 | 112 | 120 |
| Plain | 160 | 108 | 112 | 120 |
| Decoding-time | 160 | 108 | 112 | 120 |
| Training-time | 160 | 108 | 112 | 120 |
| Both | 160 | 108 | 112 | 120 |
| Note–lyric pair | 160 | 108 | 112 | 120 |
| Prompted LLM | 160 | 108 | 112 | 120 |

## Syllable-count accuracy (%)

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 100.0 | 100.0 | 100.0 | 100.0 |
| Plain | 12.8 | 13.4 | 12.5 | 17.5 |
| Decoding-time | 100.0 | 100.0 | 100.0 | 100.0 |
| Training-time | 77.2 | 76.9 | 75.4 | 73.8 |
| Both | 100.0 | 100.0 | 100.0 | 100.0 |
| Note–lyric pair | 85.9 | 79.6 | 83.5 | 82.9 |
| Prompted LLM | 20.9 | 23.1 | 22.8 | 22.9 |

## Syllable-count MAE

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 0.00 | 0.00 | 0.00 | 0.00 |
| Plain | 2.14 | 2.10 | 2.15 | 2.20 |
| Decoding-time | 0.00 | 0.00 | 0.00 | 0.00 |
| Training-time | 0.24 | 0.25 | 0.26 | 0.28 |
| Both | 0.00 | 0.00 | 0.00 | 0.00 |
| Note–lyric pair | 0.15 | 0.23 | 0.18 | 0.18 |
| Prompted LLM | 1.34 | 1.40 | 1.42 | 1.41 |

## LSR: long notes on stressed syllables (%)

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 63.1 | 47.6 | 42.2 | 45.1 |
| Plain | 39.6 | 41.1 | 42.1 | 40.4 |
| Decoding-time | 83.6 | 80.3 | 78.0 | 81.2 |
| Training-time | 50.6 | 54.9 | 53.9 | 53.7 |
| Both | 91.0 | 90.1 | 89.5 | 88.1 |
| Note–lyric pair | 44.8 | 46.6 | 38.1 | 42.2 |
| Prompted LLM | 49.6 | 52.6 | 55.1 | 50.6 |

## BR: pauses at word boundaries (%)

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | – | 86.1 | 84.4 | 81.6 |
| Plain | – | 77.9 | 81.1 | 82.8 |
| Decoding-time | – | 100.0 | 100.0 | 100.0 |
| Training-time | – | 78.5 | 82.5 | 83.1 |
| Both | – | 100.0 | 100.0 | 100.0 |
| Note–lyric pair | – | 81.5 | 84.7 | 83.9 |
| Prompted LLM | – | 78.8 | 82.4 | 80.4 |

## Perplexity (median)

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 286.8 | 256.3 | 294.4 | 278.4 |
| Plain | 143.0 | 115.3 | 141.2 | 124.4 |
| Decoding-time | 219.3 | 173.1 | 144.1 | 141.4 |
| Training-time | 174.5 | 150.3 | 159.6 | 134.4 |
| Both | 194.1 | 222.4 | 178.6 | 177.2 |
| Note–lyric pair | 153.9 | 143.2 | 120.9 | 134.8 |
| Prompted LLM | 270.5 | 276.6 | 266.0 | 226.9 |

## Keyword coverage (%)

| System | 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|
| Gold (reference) | 100.0 | 100.0 | 100.0 | 100.0 |
| Plain | 94.1 | 92.6 | 95.5 | 95.0 |
| Decoding-time | 92.8 | 92.1 | 83.9 | 82.5 |
| Training-time | 96.6 | 93.5 | 92.9 | 89.6 |
| Both | 94.7 | 91.7 | 88.4 | 83.3 |
| Note–lyric pair | 94.1 | 96.3 | 93.8 | 94.2 |
| Prompted LLM | 90.9 | 89.4 | 88.4 | 91.2 |
