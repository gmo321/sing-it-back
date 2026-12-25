| System | Count acc. | MAE | LSR | Lift | BR | PPL | Rep. | Filler | Degen. | D-1 | D-2 | KW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gold (reference) | 100.0 | 0.00 | 50.1 | +10.9 | 82.9 | 275.1 | 0.100 | 1.0 | 0.8 | 0.207 | 0.692 | 100.0 |
| Plain (preliminary: Hugging Face beam search, not our decoder) | 13.3 | 2.30 | 39.9 | -1.6 | 81.9 | 83.3 | 0.259 | 0.5 | 3.6 | 0.165 | 0.519 | 92.4 |
| Prompted LLM | 22.3 | 1.39 | 51.8 | -2.1 | 80.7 | 263.8 | 0.072 | 0.0 | 0.6 | 0.189 | 0.648 | 90.1 |
