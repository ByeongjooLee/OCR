# KMMOCR training data — OCR for Korean modern magazines in mixed script

[한국어](README.md) | [English](README.en.md)

**(Updated 2026-12-03) The introduction now describes the model currently in public use, and this English guide has been added.**

This repository provides the open training data and the data-building scripts used to train **KMMOCR** (Korean Modern Magazine OCR).

KMMOCR is an OCR system for the pages of Korean magazines of the 1920s–1960s: letterpress pages set vertically, with Hangul and Hanja (Chinese characters) mixed in every line. It inherits [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite), released by the National Diet Library of Japan. Hangul was added to the text recogniser, which was then fine-tuned on Korean magazine material. The model that finds lines and columns is NDLOCR-Lite's own, used without modification.

KMMOCR does not use generative AI. The same page always yields the same characters, and every character it reads keeps the coordinates of the line it came from. The models are small enough to run inside a web browser on an ordinary computer without a graphics card.

Anyone can use it free of charge and without an account at [modernmag.kr/ocr/?lang=en](https://modernmag.kr/ocr/?lang=en) (Korean interface: [modernmag.kr/ocr](https://modernmag.kr/ocr/)).

The program and the data were made by an individual researcher of modern Korean literature in the course of research. KMMOCR is unrelated to OpenMMLab's MMOCR.

The data are released under CC BY-NC 4.0 and the code under the MIT License. See "Terms of use" below and [LICENSE](./LICENSE); third-party components are credited in [NOTICE.md](./NOTICE.md).

Magazine titles are given in Hangul throughout, as on the site.

## Using it on the web

Open [modernmag.kr/ocr/?lang=en](https://modernmag.kr/ocr/?lang=en) and upload a page image or a PDF. Skew correction, line and column segmentation, recognition and word spacing run in one pass. Nothing needs to be installed. To try it first, start with the sample page offered on the screen.

- **You choose where the computation happens.** By default a server GPU is used: only the line crops about to enter the model are sent, and the server does not store them. If you choose local CPU, everything is computed inside your browser and the image never leaves your computer. Use this for material that cannot be shared.
- **Uncertain characters are marked.** Characters with low probability, or read differently by two models, are shown in yellow. The absence of a mark does not mean the character is right; check against the page before quoting.
- **Correct and save after reading.** Each line can be edited, and line images can be set beside their transcription for comparison. Results are saved as TXT, as JSON with line coordinates and confidence, or as XML with character coordinates.
- **Speed.** The 45-line sample page takes about 8–10 seconds on the server GPU. In-browser computation takes longer, depending on the computer.

## Using the data in this repository

Clone the repository and the line images and labels are ready to use. It is large, so you may prefer to fetch only the folders you need.

```bash
git clone https://github.com/ByeongjooLee/OCR
cd OCR
```

Read `lines.jsonl`, which has one line of text per row. The example below prints the image path and label of every training line of 『사상계』.

```python
import json
from pathlib import Path

root = Path("data/sasanggye_lines_v2")
for f in sorted(root.glob("*/lines.jsonl")):
    for line in f.open(encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == "train":
            print(f.parent / r["image"], r["label"])
```

For 『개벽』 the images are not included because of their size. "Magazines from the Korean History Database" below explains how to fetch the page scans and restore the line images.

The weights of the recognition model are not included in this repository. Recognition is available at the site above.

## A page and its detected lines

|Page|Description|
|---|---|
|<img src="./resource/viz_chogwang_1937_p127.jpg" width="420" alt="A two-tier vertically set page with 45 line boxes drawn over it">|『조광』 vol. 3 no. 4 (April 1937), p. 127: the opening page of an essay by 韓成俊 (public domain). A horizontal title and byline stand above two tiers of vertical text, with Hangul and Hanja mixed in every line. The blue boxes are the 45 lines found by the unmodified NDLOCR-Lite line detector. KMMOCR takes these boxes and reads them one line at a time. This is the sample page on the site.|

## Recognition performance

Figures for the models now in public use (recogniser E20havg12, deployed 2026-10-20; spacing model E23spavg3, deployed 2026-10-22). Issues used for testing were held out from training as whole issues.

| Test material | Size | Character error rate (CER) |
|---|---|---:|
| 『사상계』 (1950s), 10 pages confirmed by a human against the page | 7,468 characters | **1.74%** (95% CI 1.33–2.13) |
| 『사상계』, the other 50 test pages (reference still under revision) | 31,794 characters | 1.75% |
| 『문장』 and 『가톨릭청년』 (1930s–40s), test split | 9,162 lines | 2.10% |
| Horizontally set lines from real pages | 3,213 lines | 5.36% |

- On the same 10 pages of 『사상계』, the unmodified NDLOCR-Lite has a character error rate of 71.55%. It was never taught Hangul, so every Hangul position is wrong (100%), but its error on Hanja is only 11.68%. The inherited model already read the Hanja of these pages well; KMMOCR taught it Hangul on top of that (Hangul 1.52%, Hanja 2.20%).
- Word spacing is decided by a separate model that supplies only the positions of the spaces. Adding spacing does not change a single character. Spacing F1 is 0.942 on 『사상계』, 0.898 on the 1930s–40s split and 0.813 on horizontal lines.
- Weak points: horizontally set mixed-script lines (7.97%), tables and formulae, handwriting. Most training labels come from institutional transcriptions and from transcriptions by generative models; lines confirmed by a human are 0.3% of the total.

Note. Character error rate (CER) = (substituted + omitted + inserted characters) ÷ characters in the reference. Lower is better; spaces are not counted. Confidence intervals come from 10,000 page-level bootstrap resamples.

## Contents

| Path | Contents |
|---|---|
| `data/sasanggye_lines_v1/` | 14,112 line images (train 12,083 / validation 2,029), `lines.jsonl`, `charset.txt`, `stats.json` |
| `data/sasanggye_lines_v2/` | The same 308 pages of 『사상계』 as v1, 14,773 lines (train 12,680 / validation 2,093). Line boundaries that had slipped in v1 were realigned using KMMOCR's own readings. One folder per issue: `<issue>/images/<id>.webp` and `<issue>/lines.jsonl`. Extra fields: `label_prev` (v1 label), `ocr`, `ocr_alt` (KMMOCR readings), `sim` (similarity of label and reading) |
| `data/sasanggye_kmmocr_corr_v1/` | 215 lines from KMMOCR's article-level reading of 『사상계』 that were corrected against the image (grade `bronze_kmmocr_corr`). Extra fields: `label_raw`, `ocr`, `ocr_alt` (the draft before correction), `minp`, `corr` |
| `data/sasanggye_kmmocr_corr_v2/` | An enlarged edition of the above (v2.3): 26 issues, 100 articles, 1,209 corrected lines (train 954 / validation 255). Lines that might not match their image were filtered more strictly |
| `data/sasanggye_kmmocr_corr_v3/` | **Latest edition (v2.4)**: 30 issues, 112 articles, 1,490 corrected lines (train 1,173 / validation 317). It contains all lines of v1 and v2, so use this edition only. Every article readable from the page scans now at hand is finished; this is the last edition until new scans arrive |
| `data/gaebyeok_lines_v1/` | Line-label metadata for 62 issues of 『개벽』 (1920–1935), without images (see "Magazines from the Korean History Database") |
| `data/ma015_lines_v1/` etc. | 『별건곤』 (015), 『동광』 (014), 『삼천리』 (016): per issue, training line images `images/<id>.webp` (greyscale WebP, quality 90, vertical lines in their original orientation) and `lines.jsonl` (label `label`, KMMOCR R4 reading `ocr`, the institutional transcription it was compared with `ref_text`, verdict `status` and `diffs`, line box and source). Made in the same way as 『개벽』. Test issues (those whose number ends in 50) are not included |
| `rules/variant_folding_v1.json` | 223 rules folding variant characters into standard forms |
| `splits/heldout_test_issues.json` | Issues held out for evaluation (absent from the data) |
| `layout/` | Page-format statistics and column templates for 『사상계』, 『조광』, 『문장』 and 『가톨릭청년』 |
| `scripts/` | Line segmentation and alignment, skew correction, export, character language model, scoring |

## Fields of `lines.jsonl`

| Field | Meaning |
|---|---|
| `id` | Line ID (`sg_<issue>_p<page>_L<line>`) |
| `split` | `train` / `val` (split by issue) |
| `image` | Path of the line image. Vertical lines are stored upright, as printed; for training they are rotated 90° counter-clockwise |
| `label` | Transcription (NFC; variant characters folded to standard forms; historical spellings and misprints of the original kept as they are) |
| `magazine`, `issue_id`, `page_id`, `page_no`, `article` | Source |
| `box` | Line box `[x0, y0, x1, y1]` on the skew-corrected page |
| `deskew_deg` | Skew-correction angle of the page |
| `grade` | Label grade (below) |
| `rights` | Rights status, for reference (`unknown`, `pd`, `protected`) |

### Label grades

| Grade | Meaning |
|---|---|
| `gold` | Confirmed by a human against the image |
| `silver` | Two transcriptions by generative models collated, disagreements settled by rule (all of v1) |
| `bronze_kmmocr_corr` | Uncertain passages of a KMMOCR reading corrected by Claude against the image, not yet checked by a human |
| `bronze` | A single transcription by a generative model |
| `ocr_raw` | Output of an off-the-shelf OCR |
| `pseudo` | Pseudo-labels from self-training with our own model |

## How the data were made (v1)

1. Page scans are skew-corrected (±3°, maximising projection variance).
2. Lines are detected with [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite).
3. A re-read transcription by a generative model is aligned to the detected lines, using Hanja as anchors to fix line boundaries.
4. Horizontal lines, poorly aligned lines (length ratio outside 0.8–1.25, or Hanja anchors matching under 60%), lines containing uncertain characters, and lines of 61 characters or more are removed.
5. Variant characters are folded to standard forms (`rules/`).

The collection and cleaning process and its limits are described in [DATASHEET.md](DATASHEET.md) (in Korean).

## Magazines from the Korean History Database: 『개벽』 (v2, 2026-10-09)

These line labels were made by comparing the page scans of 『개벽』 (1920–1935) in the Korean History Database of the National Institute of Korean History with the Database's own transcription. Because of their size, **the images are not included, only metadata**. Fetch the page scans from the Database again and the line images are restored identically (verified pixel for pixel).

```
GB_MAG=013 python -X utf8 scripts/gb_fetch.py 0010                                  # fetch page scans (1.5 s between requests)
GB_MAG=013 python -X utf8 scripts/gb_restore.py data/gaebyeok_lines_v1 0010          # restore line images
```

- The scripts assume the original working layout (`<ROOT>/작업도구/스크립트/` for scripts, `<ROOT>/ocr_data/` for data), so copy them there to run them. `gb_ocr.py` and `gb_align.py` need internal modules not in this repository (the NDL line segmenter and the recognition model); restoring (`gb_fetch.py`, `gb_restore.py`) needs only Pillow.
- Each issue has `{issue}.lines.jsonl.gz` (lines) and `{issue}.pages.jsonl.gz` (page skew angle, size, source address); a summary is in `index.json`.
- 62 issues, 11,726 pages, 388,142 lines. Of these, 260,713 are used for training (`train=true`: `silver_ref` 193,369 + `silver_ref_fixed` 67,344). The rest are `review` (awaiting human check, 56,509 lines) and `ocr_raw` (advertisements, tables of contents and other text absent from the transcription, 70,920 lines).
- Lines were read with KMMOCR R4 and compared character by character with the Database's transcription. Where the transcription altered the original (word spacing, Hanja numerals to Arabic numerals, Hanja to Hangul readings, variant characters), the label follows the original; old tense-consonant spellings (된시옷) were written as modern tense consonants. The rules and the reason for each verdict are in the `diffs` field.
- Punctuation was not compared with the transcription. Lines with excessively long dotted leaders should be left out of training (`scripts/dot_filter.py`).
- Eight issues held out for evaluation are not included (`splits/heldout_test_issues_gaebyeok.json`).
- Extra fields: `ocr` (R4 output), `ref_text` (the stretch of transcription compared), `status` and `diffs` (verdict), `image_file` (source page file), `article`, `title`, `date` (article source).

## Retraining the model (for developers)

- The recogniser is PARSeq-tiny (about 7.4 million parameters). It starts from the published weights of NDLOCR-Lite; the same architecture trained from scratch, without those weights, failed to learn.
- The final model was trained on about 900,000 lines (901,378 lines, 15.76 million characters). This repository contains only the part that can be released. Material provided or published by the National Library of Korea (『조광』, 『문장』, 『가톨릭청년』, and its AI-OCR training data) and 『코메트』 fall under the terms of their institutions, are not included, and must be obtained from the original sources.
- Training used the training code of [PARSeq](https://github.com/baudm/parseq) as it stands, on a single graphics card (RTX 4070, 12 GB).
- `scripts/` holds skew correction (`deskew.py`), line segmentation and alignment, export, filtering of dotted leaders (`dot_filter.py`), a character language model, and fetching and restoring pages from the Korean History Database (`gb_fetch.py`, `gb_restore.py`). Many assume the original working layout, so paths must be adjusted before they will run as they are.
- The collection and cleaning of the data and its limits are in [DATASHEET.md](DATASHEET.md); changes by version are in [CHANGELOG.md](CHANGELOG.md) (both in Korean).

## Technical notes (for developers)

KMMOCR has five stages: skew correction, line and column detection, text recognition, cross-checking, and word spacing.

- **Line and column detection** uses NDLOCR-Lite's layout model (DEIMv2 [1]) with its weights unchanged.
- **Text recognition** is PARSeq [2]. The architecture and initial weights are inherited from NDLOCR-Lite; Hangul was added to the character set and the model was fine-tuned. Vertical lines are rotated 90° counter-clockwise before recognition; horizontal lines are not rotated.
- **Cross-checking**: a separately trained CRNN [3] reads the same line once more, and positions where the two readings differ are kept as uncertainty marks.
- **Word spacing**: a second PARSeq model, trained with spaces, supplies only the positions of the spaces; a space is transferred only where the two neighbouring characters agree in both readings.
- **Skew correction** rotates the page from −3° to +3° in 0.1° steps and keeps the angle at which the lines stand most sharply.

The models are trained in PyTorch and converted to ONNX; in the web browser they run on ONNX Runtime Web.

[1] Shihua Huang, Yongjie Hou, Longfei Liu, Xuanlong Yu, Xi Shen. Real-Time Object Detection Meets DINOv3. arXiv:2509.20787, 2025. (<https://arxiv.org/abs/2509.20787>)

[2] Darwin Bautista, Rowel Atienza. Scene Text Recognition with Permuted Autoregressive Sequence Models. arXiv:2207.06966, 2022. (<https://arxiv.org/abs/2207.06966>)

[3] Baoguang Shi, Xiang Bai, Cong Yao. An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition. arXiv:1507.05717, 2015. (<https://arxiv.org/abs/1507.05717>)

## Terms of use

- **Data** (`data/`, `layout/`, `rules/`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For academic and non-commercial research only.
- **Code** (`scripts/`): MIT License (`LICENSE`).
- The page scans and transcriptions of 『개벽』, 『별건곤』, 『동광』 and 『삼천리』 come from the Korean History Database of the National Institute of Korean History (https://db.history.go.kr). This repository does not contain page images.
- Material from the Korean History Database follows the copyright policy of the National Institute of Korean History. Under Article 24-2 of the Korean Copyright Act (free use of public works) it may be used for non-commercial purposes such as scholarship and research with the source acknowledged (National Institute of Korean History, Korean History Database, https://db.history.go.kr, magazine title and year of publication); this repository is used for academic research only, with no commercial purpose. The source of each line (magazine, issue, date, article, source page file) is in `lines.jsonl`.
- If the National Institute of Korean History or a rights holder tells us that a use is a problem, the material concerned will be removed from this repository as soon as it is confirmed (contact via Issues or the repository maintainer).
- Whole-page images are not distributed. Only line-level crops made for training, and their labels, are provided.
- Rights in the original works belong to their copyright holders. A rights holder who wishes a particular text to be excluded may say so in this repository's Issues; after confirmation the lines will be removed in the next version.
- Third-party components are credited in [NOTICE.md](NOTICE.md).

This English text is a translation for convenience. Where it differs from the Korean [README.md](README.md), the Korean text governs.

## Citation

Citation details will be added once the paper is published.
