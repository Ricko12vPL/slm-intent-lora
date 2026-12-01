# Data notice

`data/processed/train.jsonl` and `data/processed/val.jsonl` are derived from BANKING77:

- Source: https://huggingface.co/datasets/PolyAI/banking77, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`.
- Authors: Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, Ivan Vulić. "Efficient Intent Detection with Dual Sentence Encoders", Proceedings of the 2nd Workshop on NLP for ConvAI, 2020.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.
- Changes: rows of the upstream train file were split 90/10 (stratified, seed 0); each row got an ID equal to its position in the upstream file; label names were lower-cased and a trailing "?" was removed.

The upstream test file is not redistributed here; `make data` downloads it and checks its SHA-256.
